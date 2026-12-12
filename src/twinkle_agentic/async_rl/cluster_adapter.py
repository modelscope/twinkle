# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from twinkle import Platform
from twinkle.utils import get_logger

logger = get_logger()

_GIB = 1024**3
_ALLOWED_OVERRIDE_KEYS = frozenset({
    'trainer_model_parallel_width',
    'sampler_model_parallel_width',
    'sampler_replicas',
    'flex_gpus',
    'max_num_seqs',
})
#: The lend gate's cost stands on the rolling average of the last so many measured lend cycles.
_SWITCH_COST_WINDOW = 3
#: Stand-in cycle cost (seconds) until a first lend->reclaim cycle has been measured.
_SWITCH_COST_FALLBACK_S = 10.0


@dataclass(frozen=True)
class RolePlacement:
    """Immutable physical placement of one complete model role."""

    role: str
    model_parallel_width: int
    replica_count: int
    ranks: tuple[int, ...]
    gpus_per_worker: int

    def __post_init__(self) -> None:
        if self.model_parallel_width < 1 or self.replica_count < 1 or self.gpus_per_worker < 1:
            raise ValueError(f'{self.role}: widths and replica_count must be positive.')
        expected = self.gpus_per_worker * self.replica_count
        if len(self.ranks) != expected:
            raise ValueError(f'{self.role}: {len(self.ranks)} ranks do not match '
                             f'gpus_per_worker*replica_count={expected}.')
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError(f'{self.role}: physical ranks contain duplicates.')
        if self.gpus_per_worker != self.model_parallel_width:
            raise ValueError(f'{self.role}: gpus_per_worker must equal model_parallel_width.')


@dataclass(frozen=True)
class RLResourcePlan:
    """Complete validated resource plan applied before Ray initialization."""

    trainer: RolePlacement
    sampler: RolePlacement
    auxiliaries: tuple[RolePlacement, ...] = ()
    flex_ranks: tuple[int, ...] = ()
    max_num_seqs: int | None = None
    explanation: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        roles = [self.trainer, self.sampler, *self.auxiliaries]
        physical = [rank for role in roles for rank in role.ranks]
        if len(physical) != len(set(physical)):
            raise ValueError('role ranks must not overlap.')
        if set(self.flex_ranks) & set(physical):
            raise ValueError('flex ranks must be disjoint from initialized roles.')
        if len(self.flex_ranks) != len(set(self.flex_ranks)):
            raise ValueError('flex ranks contain duplicates.')
        allocated = set(physical) | set(self.flex_ranks)
        if allocated and allocated != set(range(max(allocated) + 1)):
            raise ValueError('role and flex physical ranks must form a contiguous range from zero.')

    @property
    def total_physical_gpus(self) -> int:
        ranks = set(self.flex_ranks)
        for role in (self.trainer, self.sampler, *self.auxiliaries):
            ranks.update(role.ranks)
        return len(ranks)

    def describe(self) -> str:
        roles = (self.trainer, self.sampler, *self.auxiliaries)
        rows = [
            f'{role.role}: mp={role.model_parallel_width}, replicas={role.replica_count}, '
            f'ranks={list(role.ranks)}' for role in roles
        ]
        rows.append(f'flex_ranks={list(self.flex_ranks)}, physical_gpus={self.total_physical_gpus}')
        rows.extend(self.explanation)
        return '\n'.join(rows)


@dataclass(frozen=True)
class ModelMemoryEstimate:
    """Per-card memory footprint of one model sharded to a given width."""

    parameter_count: int
    weight_bytes: int
    runtime_reserve_bytes: int
    kv_bytes_per_token: int
    graph_reserve_bytes: int


class RLResourceEstimator:
    """Pure, deterministic estimator: it never creates actors and never reads a caller's config object."""

    def __init__(self, *, gpu_memory_gib: float, utilization: float = 0.9):
        if gpu_memory_gib <= 0:
            raise ValueError('gpu_memory_gib must be positive.')
        if not 0 < utilization <= 1:
            raise ValueError('utilization must be in (0, 1].')
        self.card_bytes = int(gpu_memory_gib * _GIB)
        self.utilization = utilization

    @staticmethod
    def prompt_length_summary(lengths: Iterable[int]) -> dict[str, int]:
        """Percentile summary of the encoded prompt lengths (the KV / max-seqs sizing input)."""
        values = sorted(int(value) for value in lengths)
        if not values or values[0] < 0:
            raise ValueError('prompt lengths must be a non-empty sequence of non-negative integers.')

        def percentile(q: float) -> int:
            return values[min(len(values) - 1, math.ceil(q * len(values)) - 1)]

        return {
            'p50': percentile(0.50),
            'p95': percentile(0.95),
            'p99': percentile(0.99),
            'max': values[-1],
        }

    @staticmethod
    def _dtype_bytes(dtype: Any, *, quantization: str | None = None) -> float:
        if quantization:
            value = quantization.lower()
            if 'int4' in value or 'awq' in value or 'gptq' in value:
                return 0.5
            if 'int8' in value or '8bit' in value or 'fp8' in value:
                return 1.0
        value = str(dtype or 'float32').lower()
        if any(name in value for name in ('float16', 'bfloat16', 'half')):
            return 2.0
        if 'float64' in value:
            return 8.0
        if 'int8' in value or 'fp8' in value:
            return 1.0
        return 4.0

    @staticmethod
    def _parameter_count(config: Any) -> int:
        """Params from the HF config's shape fields (or the checkpoint's own ``num_parameters``)."""
        explicit = getattr(config, 'num_parameters', None)
        if isinstance(explicit, int) and explicit > 0:
            return explicit
        hidden = int(getattr(config, 'hidden_size', 0) or getattr(config, 'd_model', 0) or 0)
        layers = int(getattr(config, 'num_hidden_layers', 0) or getattr(config, 'num_layers', 0) or 0)
        vocab = int(getattr(config, 'vocab_size', 0) or 0)
        intermediate = int(getattr(config, 'intermediate_size', 0) or 4 * hidden)
        heads = int(getattr(config, 'num_attention_heads', 0) or 1)
        kv_heads = int(getattr(config, 'num_key_value_heads', 0) or heads)
        experts = int(getattr(config, 'num_local_experts', 0) or getattr(config, 'num_experts', 0) or 1)
        shared_experts = int(getattr(config, 'num_shared_experts', 0) or 0)
        if min(hidden, layers, vocab) <= 0:
            raise ValueError('HF config must expose hidden size, layer count, and vocab size for estimation.')
        head_dim = hidden // heads
        attention = 2 * hidden * hidden + 2 * hidden * kv_heads * head_dim
        mlp = 3 * hidden * intermediate * experts + 3 * hidden * intermediate * shared_experts
        return int(vocab * hidden + layers * (attention + mlp + 4 * hidden))

    def model_memory(self,
                     config: Any,
                     *,
                     model_parallel_width: int,
                     quantization: str | None = None,
                     enforce_eager: bool = False,
                     runtime_reserve_gib: float = 1.0) -> ModelMemoryEstimate:
        """Weights + KV-per-token + reserves of one model sharded across ``model_parallel_width``."""
        if model_parallel_width < 1:
            raise ValueError('model_parallel_width must be positive.')
        parameter_count = self._parameter_count(config)
        dtype_bytes = self._dtype_bytes(getattr(config, 'torch_dtype', None), quantization=quantization)
        weight_bytes = math.ceil(parameter_count * dtype_bytes / model_parallel_width)
        layers = int(getattr(config, 'num_hidden_layers', 0) or getattr(config, 'num_layers', 0) or 0)
        hidden = int(getattr(config, 'hidden_size', 0) or getattr(config, 'd_model', 0) or 0)
        heads = int(getattr(config, 'num_attention_heads', 0) or 1)
        kv_heads = int(getattr(config, 'num_key_value_heads', 0) or heads)
        raw_head_dim = getattr(config, 'head_dim', None)
        try:
            head_dim = int(raw_head_dim)
        except (TypeError, ValueError):
            head_dim = 0
        if head_dim <= 0:
            head_dim = hidden // max(1, heads)
        kv_dtype_bytes = self._dtype_bytes(getattr(config, 'torch_dtype', None))
        kv_bytes = math.ceil(2 * layers * kv_heads * head_dim * kv_dtype_bytes / model_parallel_width)
        graph_reserve = 0 if enforce_eager else int(min(1.0, max(0.15, parameter_count / 1e11)) * _GIB)
        return ModelMemoryEstimate(
            parameter_count=parameter_count,
            weight_bytes=weight_bytes,
            runtime_reserve_bytes=int(runtime_reserve_gib * _GIB),
            kv_bytes_per_token=kv_bytes,
            graph_reserve_bytes=graph_reserve)

    def _minimum_width(self, config: Any, candidates: Sequence[int], *, quantization: str | None,
                       enforce_eager: bool) -> tuple[int, ModelMemoryEstimate]:
        """The narrowest candidate width whose weights + reserves fit one card's budget."""
        budget = int(self.card_bytes * self.utilization)
        for width in sorted(set(candidates)):
            estimate = self.model_memory(
                config, model_parallel_width=width, quantization=quantization, enforce_eager=enforce_eager)
            if estimate.weight_bytes + estimate.runtime_reserve_bytes + estimate.graph_reserve_bytes < budget:
                return width, estimate
        largest = max(candidates)
        estimate = self.model_memory(
            config, model_parallel_width=largest, quantization=quantization, enforce_eager=enforce_eager)
        deficit = estimate.weight_bytes + estimate.runtime_reserve_bytes + estimate.graph_reserve_bytes - budget
        raise ValueError(f'model does not fit at width={largest}; per-card memory deficit is '
                         f'{max(0, deficit) / _GIB:.2f} GiB.')

    def estimate(self,
                 *,
                 hf_config: Any,
                 trainer_gpus: int,
                 auxiliary_widths: Mapping[str, int],
                 sampler_width: int,
                 prompt_lengths: Sequence[int],
                 max_completion_length: int,
                 trainer_parallel_spec: str | None = None,
                 sampler_quantization: str | None = None,
                 sampler_eager: bool = False,
                 sampler_context: int | None = None,
                 sampler_max_num_seqs: int | None = None,
                 resource_mode: str = 'manual',
                 resource_overrides: Mapping[str, Any] | None = None,
                 resource_flex_gpus: int = 0,
                 resource_total_gpus: int | None = None) -> RLResourcePlan:
        """One complete plan: trainer / sampler widths, replicas, auxiliaries, and the flex pool.

        Every input is a plain value the caller read off its own configuration: ``sampler_width``
        is the sampler's configured model-parallel width, ``sampler_context`` its context cap and
        ``sampler_max_num_seqs`` its configured sequence limit. The whole ``resource_overrides`` key
        set is validated against ``_ALLOWED_OVERRIDE_KEYS`` up front.
        """
        if trainer_gpus < 1:
            raise ValueError('trainer_gpus must be positive and remains fixed for the whole run.')
        overrides = dict(resource_overrides or {})
        unknown = sorted(set(overrides) - _ALLOWED_OVERRIDE_KEYS)
        if unknown:
            raise ValueError(f'unknown resource_overrides keys: {unknown}; allowed keys: '
                             f'{sorted(_ALLOWED_OVERRIDE_KEYS)}.')
        factors = [value for value in range(1, trainer_gpus + 1) if trainer_gpus % value == 0]
        if trainer_parallel_spec:
            from twinkle import DeviceMesh
            trainer_mesh = DeviceMesh.from_spec(trainer_parallel_spec)
            if trainer_mesh.world_size != trainer_gpus:
                raise ValueError(f'explicit parallel_spec {trainer_parallel_spec!r} has world_size='
                                 f'{trainer_mesh.world_size}, expected the fixed trainer GPU count '
                                 f'{trainer_gpus}.')
            trainer_width = trainer_gpus // trainer_mesh.data_world_size
            overridden_width = overrides.get('trainer_model_parallel_width')
            if overridden_width is not None and int(overridden_width) != trainer_width:
                raise ValueError('trainer_model_parallel_width cannot contradict an explicit parallel_spec; '
                                 f'the spec implies width={trainer_width}, override={overridden_width}.')
        else:
            trainer_width, _ = self._minimum_width(hf_config, factors, quantization=None, enforce_eager=True)
        trainer_width = int(overrides.get('trainer_model_parallel_width', trainer_width))
        if trainer_width < 1 or trainer_gpus % trainer_width:
            raise ValueError('trainer_model_parallel_width must be positive and divide the fixed trainer '
                             'GPU count.')
        trainer_memory = self.model_memory(hf_config, model_parallel_width=trainer_width, enforce_eager=True)
        trainer_required = trainer_memory.weight_bytes + trainer_memory.runtime_reserve_bytes
        if trainer_required >= int(self.card_bytes * self.utilization):
            deficit = trainer_required - int(self.card_bytes * self.utilization)
            raise ValueError(f'trainer_model_parallel_width={trainer_width} does not fit; per-card memory '
                             f'deficit is {deficit / _GIB:.2f} GiB before optimizer and activation reserves.')

        candidates = sorted(set(factors + [sampler_width]))
        sampler_width, memory = self._minimum_width(
            hf_config, candidates, quantization=sampler_quantization, enforce_eager=sampler_eager)
        sampler_width = int(overrides.get('sampler_model_parallel_width', sampler_width))
        if sampler_width < 1:
            raise ValueError('sampler_model_parallel_width must be positive.')
        # An override changes per-card weight/KV memory, so all downstream limits use the overridden width.
        memory = self.model_memory(
            hf_config,
            model_parallel_width=sampler_width,
            quantization=sampler_quantization,
            enforce_eager=sampler_eager)
        required = memory.weight_bytes + memory.runtime_reserve_bytes + memory.graph_reserve_bytes
        if required >= int(self.card_bytes * self.utilization):
            deficit = required - int(self.card_bytes * self.utilization)
            raise ValueError(f'sampler_model_parallel_width={sampler_width} does not fit; per-card memory '
                             f'deficit is {deficit / _GIB:.2f} GiB.')
        lengths = self.prompt_length_summary(prompt_lengths)
        total_p95 = lengths['p95'] + int(max_completion_length)
        max_context = lengths['max'] + int(max_completion_length)
        engine_context = sampler_context
        if engine_context is not None and max_context > engine_context:
            raise ValueError(f'dataset max total length {max_context} exceeds engine context {engine_context}.')
        budget = int(self.card_bytes * self.utilization)
        kv_budget = budget - memory.weight_bytes - memory.runtime_reserve_bytes - memory.graph_reserve_bytes
        if kv_budget <= 0:
            raise ValueError('sampler KV budget is non-positive after weights and runtime reserves.')
        # Tokens the KV cache can hold -- the cap on live sequences. max_num_batched_tokens is a
        # throughput knob, not derived here; the engine default stands unless the user sets it.
        kv_tokens = max(1, math.floor(0.95 * kv_budget / max(1, memory.kv_bytes_per_token)))
        max_seqs = max(1, kv_tokens // max(1, total_p95))
        if sampler_max_num_seqs is not None:
            max_seqs = min(max_seqs, sampler_max_num_seqs)
        max_seqs = int(overrides.get('max_num_seqs', max_seqs))
        if max_seqs < 1:
            raise ValueError('max_num_seqs must be positive.')
        if sampler_max_num_seqs is not None and max_seqs > sampler_max_num_seqs:
            raise ValueError(f'max_num_seqs override {max_seqs} exceeds the configured engine limit '
                             f'{sampler_max_num_seqs}.')

        sampler_replicas = int(overrides.get('sampler_replicas', 1))
        if sampler_replicas < 1:
            raise ValueError('sampler_replicas must be positive.')
        flex_gpus = int(overrides.get('flex_gpus', resource_flex_gpus))
        if flex_gpus < 0:
            raise ValueError('flex_gpus must be non-negative.')
        total_cap = resource_total_gpus
        auto_filled = False
        if total_cap is not None and 'sampler_replicas' not in overrides:
            # An explicit cap fills whole extra sampler replicas from the remaining cards; an
            # explicit sampler_replicas override wins, and leftover cards below one width stay unused.
            fixed = trainer_gpus + flex_gpus + sum(int(width) for _, width in auxiliary_widths.items())
            extra = max(0, total_cap - fixed - sampler_width) // sampler_width
            sampler_replicas += extra
            auto_filled = extra > 0
        next_rank = trainer_gpus
        trainer = RolePlacement('trainer', trainer_width, trainer_gpus // trainer_width, tuple(range(trainer_gpus)),
                                trainer_width)
        sampler_ranks = tuple(range(next_rank, next_rank + sampler_width * sampler_replicas))
        sampler = RolePlacement('sampler', sampler_width, sampler_replicas, sampler_ranks, sampler_width)
        next_rank += len(sampler_ranks)
        auxiliaries = []
        for role, width in auxiliary_widths.items():
            if width < 1:
                raise ValueError(f'{role}: auxiliary width must be positive.')
            ranks = tuple(range(next_rank, next_rank + width))
            auxiliaries.append(RolePlacement(role, width, 1, ranks, width))
            next_rank += width
        flex_ranks = tuple(range(next_rank, next_rank + flex_gpus))
        next_rank += flex_gpus
        if resource_mode == 'adaptive' and flex_gpus \
                and flex_gpus < sampler_width:
            raise ValueError(f'resource_flex_gpus={flex_gpus} cannot hold one complete sampler replica of '
                             f'width {sampler_width}. Increase the flex reservation or set it to zero.')
        if total_cap is not None and next_rank > total_cap:
            raise ValueError(f'resource plan needs {next_rank} GPUs but resource_total_gpus={total_cap}.')
        return RLResourcePlan(
            trainer=trainer,
            sampler=sampler,
            auxiliaries=tuple(auxiliaries),
            flex_ranks=flex_ranks,
            max_num_seqs=max_seqs,
            explanation=(
                f'prompt p50/p95/p99/max={lengths["p50"]}/{lengths["p95"]}/{lengths["p99"]}/{lengths["max"]}',
                f'sampler KV budget={kv_budget / _GIB:.2f} GiB per card',
                *(() if not auto_filled else
                  (f'sampler replicas auto-filled to {sampler_replicas} from resource_total_gpus={total_cap}', )),
            ))


def resource_device_groups(plan: RLResourcePlan) -> list[tuple[str, list[int]]]:
    """The twinkle DeviceGroups a planned run initializes with (trainer, sampler, auxiliaries, flex).

    ``resource_flex`` only reserves the flex ranks: no actor is built on it, :class:`ClusterAdapter`
    places replicas there by rank (``spare_ranks``).
    """
    groups = [('model', list(plan.trainer.ranks)), ('sampler', list(plan.sampler.ranks))]
    groups.extend((role.role, list(role.ranks)) for role in plan.auxiliaries)
    if plan.flex_ranks:
        groups.append(('resource_flex', list(plan.flex_ranks)))
    return groups


class ClusterAdapter:
    """Moves replicas toward the busiest role, and lends the trainer's devices while it waits.

    ``roles`` maps a name to a pool handle with ``pressure()`` / ``add_workers`` /
    ``remove_workers``. :meth:`adjust` moves one replica's devices to the busiest role when its
    windowed average pressure exceeds the idlest by ``ratio_up`` (until ``ratio_down``),
    ``cooldown`` calls apart. :meth:`lend` offloads ``model`` and grows the busiest role onto
    ``lend_ranks`` while the trainer waits, only when the wait outruns the measured lend-cycle
    cost; :meth:`reclaim` retires those replicas and reloads the model. With
    ``engine_memory_fraction``, a lend is skipped when measured headroom cannot fit the
    engine's reserve (OOM on the grown replica is the last-resort guard). New replicas pass
    through ``warmups[role]``; ``widths[role]`` is one replica's device count. Paired
    ``before_lend`` / ``after_reclaim`` callbacks prepare and restore weights around
    offload/reload.

    Known gap (TODO): ``adjust``'s move does not weigh its own cost (resubmitted in-flight
    requests, warmup weight sync); it sees only the pressure ratio and a blind cooldown.
    """

    def __init__(self,
                 roles: Mapping[str, Any],
                 *,
                 model: Any = None,
                 lend_ranks: Sequence[int] | None = None,
                 spare_ranks: Sequence[int] = (),
                 warmups: Mapping[str, Callable[[Any], None]] | None = None,
                 before_lend: Mapping[str, Callable[[], None]] | None = None,
                 after_reclaim: Mapping[str, Callable[[], None]] | None = None,
                 widths: Mapping[str, int] | None = None,
                 window: int = 3,
                 ratio_up: float = 1.5,
                 ratio_down: float = 1.2,
                 cooldown: int = 5,
                 lend_idle_ratio: float = 0.3,
                 engine_memory_fraction: float | None = None):
        if not roles:
            raise ValueError('ClusterAdapter needs at least one role.')
        if engine_memory_fraction is not None and not 0 < engine_memory_fraction <= 1:
            raise ValueError(f'engine_memory_fraction must be in (0, 1], got {engine_memory_fraction}.')
        if window < 1 or cooldown < 0:
            raise ValueError(f'window must be >= 1 and cooldown >= 0, got {window} / {cooldown}.')
        if not 1.0 <= ratio_down <= ratio_up:
            raise ValueError(f'need 1 <= ratio_down <= ratio_up, got {ratio_down} / {ratio_up}.')
        if lend_ranks and model is None:
            raise ValueError('lend_ranks are the trainer\'s devices: pass the trainer model to offload.')
        if set(before_lend or {}) != set(after_reclaim or {}):
            raise ValueError('before_lend and after_reclaim must name the same roles.')
        unknown = sorted((set(warmups or {}) | set(widths or {}) | set(before_lend or {})) - set(roles))
        if unknown:
            raise ValueError(f'callbacks / widths name unknown roles {unknown}; roles are {sorted(roles)}.')
        if set(spare_ranks) & set(lend_ranks or ()):
            raise ValueError('spare_ranks and lend_ranks must not overlap.')
        self.roles = dict(roles)
        self.model = model
        self.lend_ranks = tuple(lend_ranks or ())
        self.warmups = dict(warmups or {})
        self.before_lend = dict(before_lend or {})
        self.after_reclaim = dict(after_reclaim or {})
        self.widths = {name: int((widths or {}).get(name, 1)) for name in self.roles}
        self.window = window
        self.ratio_up = ratio_up
        self.ratio_down = ratio_down
        self.cooldown = cooldown
        self.lend_idle_ratio = lend_idle_ratio
        #: the fraction of a card the grown engine reserves (``None``: no budget, the OOM guard alone)
        self.engine_memory_fraction = engine_memory_fraction
        self._spare = sorted(spare_ranks)
        self._history = {name: deque(maxlen=window) for name in self.roles}
        self._engaged = False
        self._cooldown = 0
        #: the role holding replicas on ``lend_ranks``, until ``reclaim``
        self._lent: str | None = None
        # Retain failed rollback state so reclaim cannot hand a merged model back to training.
        self._pending_restore: str | None = None
        #: measured seconds of each lend->reclaim cycle (grow leg + retire/reload leg), most recent last
        self._switch_overheads: list[float] = []
        #: the grow leg's seconds of the cycle now running; ``reclaim`` folds it into the history
        self._lend_duration = 0.0
        self._lock = threading.Lock()

    def __getstate__(self):
        # Pickled into the remote StreamingDriver actor: only the process-local lock cannot
        # cross the boundary; drop it and rebuild on the receiving side.
        state = self.__dict__.copy()
        state.pop('_lock', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def adjust(self) -> None:
        """Read the roles' pressure and move at most one replica's devices to the busiest role."""
        with self._lock:
            for name, handle in self.roles.items():
                self._history[name].append(float(handle.pressure()))
            if self._cooldown > 0:
                self._cooldown -= 1
                return
            if any(len(history) < self.window for history in self._history.values()):
                return
            averages = {name: statistics.fmean(history) for name, history in self._history.items()}
            hot = max(averages, key=averages.get)
            cold = min((name for name in averages if name != hot), key=averages.get, default=None)
            ratio = averages[hot] / max(averages[cold] if cold is not None else 0.0, 1e-6)
            self._engaged = ratio > (self.ratio_down if self._engaged else self.ratio_up)
            if self._engaged and self._move(hot, cold):
                self._cooldown = self.cooldown

    def lend(self, train_idle_ratio: float, waited: float | None = None) -> None:
        """Offload the trainer and grow the busiest role onto ``lend_ranks``; only while it waits.

        ``waited`` is the last wait's sampler-caused seconds; lending is skipped unless it
        outruns the measured cycle cost (``None`` leaves the decision to ``train_idle_ratio``).
        """
        with self._lock:
            if (not self.lend_ranks or self._lent is not None or self._pending_restore is not None
                    or train_idle_ratio <= self.lend_idle_ratio):
                return
            if waited is not None and waited <= self._switch_cost():
                return
            pressures = {name: float(handle.pressure()) for name, handle in self.roles.items()}
            name = max(pressures, key=pressures.get)
            width = self.widths[name]
            count = len(self.lend_ranks) // width
            if count == 0:
                return
            started = time.monotonic()
            self._pending_restore = name
            lend_targets = list(self.lend_ranks[:count * width])
            try:
                if name in self.before_lend:
                    self.before_lend[name]()
                self.model.offload_to_cpu()
                # Budget first: the trainer's residual footprint stays on its ranks after the
                # offload, so the engine's reserve can exceed what is left; skipping costs one reload.
                headroom = self._lend_headroom()
                if headroom is not None and headroom < 0:
                    self._restore_trainer()
                    logger.warning(f'ClusterAdapter: lend to {name} skipped on ranks {lend_targets}: after the '
                                   f'trainer offload a reserve of {self.engine_memory_fraction:.0%} of the card '
                                   f'leaves {headroom:.1%} at the tightest rank; lower the engine memory '
                                   'utilization to enable lending.')
                    return
                self.roles[name].add_workers(count, warmup=self.warmups.get(name), ranks=lend_targets)
            except BaseException as exc:
                if not Platform.is_out_of_memory(exc):
                    self._restore_trainer()
                    raise
                # The engine still ran out despite the plan: retire the half-built replica,
                # reload the trainer and skip the lend instead of crashing.
                try:
                    self.roles[name].remove_workers(ranks=lend_targets)
                except BaseException:
                    logger.warning(f'ClusterAdapter: lend cleanup remove_workers failed on {lend_targets}.')
                self._restore_trainer()
                logger.warning(f'ClusterAdapter: lend skipped on ranks {lend_targets}: insufficient GPU headroom '
                               f'({exc}); lower --vllm_gpu_memory_utilization to enable lending.')
                return
            self._lend_duration = time.monotonic() - started
            self._lent = name
            logger.info(f'ClusterAdapter: lent trainer ranks {list(self.lend_ranks[:count * width])} to {name}.')

    def reclaim(self) -> None:
        """Retire the replicas on ``lend_ranks`` and reload the trainer; a no-op when nothing is lent."""
        with self._lock:
            if self._lent is None:
                if self._pending_restore is not None:
                    self._restore_trainer()
                return
            name, self._lent = self._lent, None
            started = time.monotonic()
            try:
                self.roles[name].remove_workers(ranks=list(self.lend_ranks))
            finally:
                self._restore_trainer()
            self._switch_overheads.append(self._lend_duration + (time.monotonic() - started))
            self._lend_duration = 0.0

    def _lend_headroom(self) -> float | None:
        """The card fraction left at the tightest trainer rank after the engine's reserve.

        ``None`` means no budget to plan with (no fraction given or unmeasurable); the OOM
        guard on the grow stays the only check.
        """
        if self.engine_memory_fraction is None:
            return None
        probe = getattr(self.model, 'lend_headroom', None)
        return None if probe is None else probe(self.engine_memory_fraction)

    def _restore_trainer(self) -> None:
        self.model.reload_to_gpu()
        if self._pending_restore in self.after_reclaim:
            self.after_reclaim[self._pending_restore]()
        self._pending_restore = None

    def _switch_cost(self) -> float:
        """The rolling-average seconds of one lend->reclaim cycle; a stand-in value until one is measured."""
        recent = self._switch_overheads[-_SWITCH_COST_WINDOW:]
        return sum(recent) / len(recent) if recent else _SWITCH_COST_FALLBACK_S

    def _move(self, hot: str, cold: str | None) -> bool:
        """One replica's devices to ``hot``: spare ranks first, else a replica retired from ``cold``."""
        width = self.widths[hot]
        if len(self._spare) < width and cold is not None and len(self._spare) + self.widths[cold] >= width:
            try:
                released = self.roles[cold].remove_workers(1)
            except ValueError:  # its last replica: it has nothing to give
                released = []
            self._spare = sorted(set(self._spare) | (set(released) - set(self.lend_ranks)))
        if len(self._spare) < width:
            return False
        ranks, self._spare = self._spare[:width], self._spare[width:]
        try:
            self.roles[hot].add_workers(1, warmup=self.warmups.get(hot), ranks=ranks)
        except BaseException:
            self._spare = sorted(self._spare + ranks)
            raise
        logger.info(f'ClusterAdapter: ranks {ranks} -> {hot}.')
        return True

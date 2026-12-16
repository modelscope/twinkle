# Copyright (c) ModelScope Contributors. All rights reserved.
# Packing algorithms are adapted from AReaL (Apache-2.0).
from __future__ import annotations

import heapq
import math
import torch
import torch.distributed as dist
from dataclasses import dataclass
from typing import Any, Callable, Literal

from twinkle.processor.base import InputProcessor
from twinkle.processor.precollate import is_precollated_batch, precollated_sample_counts
from twinkle.processor.tasks import get_task_spec


@dataclass(frozen=True)
class MicroBatchConfig:
    micro_batch_size: int
    dynamic_batching: bool = False
    max_tokens_per_micro_batch: int | None = None
    packing_algorithm: Literal['ffd', 'kk'] = 'ffd'
    # Execution order of the planned micro-batches: "none" keeps plan order, "descending"
    # runs heavy batches first, "ends_small" also parks light batches at both ends.
    micro_batch_order: Literal['none', 'descending', 'ends_small'] = 'none'

    def __post_init__(self):
        if self.micro_batch_size <= 0:
            raise ValueError(f'micro_batch_size must be positive, got {self.micro_batch_size}')
        if self.packing_algorithm not in ('ffd', 'kk'):
            raise ValueError(f'packing_algorithm must be ffd or kk, got {self.packing_algorithm!r}')
        if self.micro_batch_order not in ('none', 'descending', 'ends_small'):
            raise ValueError(
                f'micro_batch_order must be none, descending or ends_small, got {self.micro_batch_order!r}')
        if self.dynamic_batching and (self.max_tokens_per_micro_batch is None or self.max_tokens_per_micro_batch <= 0):
            raise ValueError('max_tokens_per_micro_batch must be positive when dynamic_batching=true')

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> MicroBatchConfig | None:
        option_names = (
            'micro_batch_size',
            'dynamic_batching',
            'max_tokens_per_micro_batch',
            'packing_algorithm',
            'micro_batch_order',
        )
        if not any(name in kwargs for name in option_names):
            return None
        if 'micro_batch_size' in kwargs and kwargs['micro_batch_size'] is None:
            if kwargs.get('dynamic_batching') or kwargs.get('max_tokens_per_micro_batch') is not None:
                raise ValueError('micro_batch_size is required when configuring micro-batching')
            for name in option_names:
                kwargs.pop(name, None)
            return None
        if 'micro_batch_size' not in kwargs:
            raise ValueError('micro_batch_size is required when configuring micro-batching')
        return cls(
            micro_batch_size=int(kwargs.pop('micro_batch_size')),
            dynamic_batching=bool(kwargs.pop('dynamic_batching', False)),
            max_tokens_per_micro_batch=kwargs.pop('max_tokens_per_micro_batch', None),
            packing_algorithm=kwargs.pop('packing_algorithm', 'ffd'),
            micro_batch_order=kwargs.pop('micro_batch_order', 'none'),
        )


def sequence_length(model_input: dict[str, Any] | list | tuple) -> int:
    """Return the token count of one encoded row or packed group."""
    if isinstance(model_input, (list, tuple)):
        return sum(sequence_length(item) for item in model_input)
    input_ids = model_input['input_ids']
    return int(input_ids.shape[-1]) if hasattr(input_ids, 'shape') else len(input_ids)


def _batch_cost(group: list[int], lengths: list[int], padding_free: bool) -> int:
    if not group:
        return 0
    values = [lengths[index] for index in group]
    return sum(values) if padding_free else max(values) * len(values)


def _fits(group: list[int], index: int, lengths: list[int], config: MicroBatchConfig, padding_free: bool) -> bool:
    if len(group) >= config.micro_batch_size:
        return False
    candidate = [*group, index]
    return _batch_cost(candidate, lengths, padding_free) <= config.max_tokens_per_micro_batch


def _ffd_allocate(lengths: list[int], config: MicroBatchConfig, padding_free: bool,
                  min_micro_batches: int) -> list[list[int]]:
    groups: list[list[int]] = [[] for _ in range(min_micro_batches)]
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        candidates = [
            group_index for group_index, group in enumerate(groups)
            if _fits(group, index, lengths, config, padding_free)
        ]
        if not candidates:
            groups.append([index])
            continue
        group_index = min(
            candidates,
            key=lambda candidate: (
                _batch_cost(groups[candidate], lengths, padding_free),
                len(groups[candidate]),
            ),
        )
        groups[group_index].append(index)
    return [group for group in groups if group]


class _KKSet:
    __slots__ = ('total', 'items')

    def __init__(self):
        self.total = 0
        self.items: list[int] = []

    def add(self, index: int, value: int) -> None:
        self.items.append(index)
        self.total += value

    def merge(self, other: _KKSet) -> None:
        self.items.extend(other.items)
        self.total += other.total

    def __lt__(self, other: _KKSet) -> bool:
        return (self.total, len(self.items), self.items) < (other.total, len(other.items), other.items)


class _KKState:
    __slots__ = ('sets', )

    def __init__(self, items: list[tuple[int, int]], group_count: int):
        self.sets = [_KKSet() for _ in range(group_count)]
        for group, (index, value) in zip(self.sets, items, strict=False):
            group.add(index, value)
        self.sets.sort(reverse=True)

    @property
    def spread(self) -> int:
        return self.sets[0].total - self.sets[-1].total

    def merge(self, other: _KKState) -> None:
        for index in range(len(self.sets)):
            self.sets[index].merge(other.sets[-1 - index])
        self.sets.sort(reverse=True)

    def __lt__(self, other: _KKState) -> bool:
        return self.spread > other.spread


def _kk_partition(lengths: list[int], group_count: int, *, equal_size: bool = False) -> list[list[int]]:
    ordered = sorted((value, index) for index, value in enumerate(lengths))
    if equal_size:
        if len(ordered) % group_count:
            raise ValueError(f'equal-size KK needs len(lengths) % group_count == 0, got {len(ordered)} % {group_count}')
        # Seeding each state with one item per group keeps every final group the same size.
        seeds = [ordered[start:start + group_count] for start in range(0, len(ordered), group_count)]
    else:
        seeds = [[item] for item in ordered]
    queue = []
    for seed in seeds:
        heapq.heappush(queue, _KKState([(index, value) for value, index in seed], group_count))
    while len(queue) > 1:
        first = heapq.heappop(queue)
        second = heapq.heappop(queue)
        first.merge(second)
        heapq.heappush(queue, first)
    return [group.items for group in queue[0].sets if group.items]


def _kk_allocate(lengths: list[int], config: MicroBatchConfig, padding_free: bool,
                 min_micro_batches: int) -> list[list[int]]:
    capacity = config.max_tokens_per_micro_batch
    group_count = max(min_micro_batches, math.ceil(sum(lengths) / capacity))
    while group_count <= len(lengths):
        groups = _kk_partition(lengths, group_count)
        if all(
                len(group) <= config.micro_batch_size and _batch_cost(group, lengths, padding_free) <= capacity
                for group in groups):
            return groups
        group_count += 1
    raise ValueError('unable to construct a valid KK micro-batch plan')


def _reorder_micro_batches(plan: list[list[int]], lengths: list[int], config: MicroBatchConfig,
                           padding_free: bool) -> list[list[int]]:
    """Order planned micro-batches for execution by their packed or padded cost.

    The plan covers every sample exactly once regardless of list order, and
    ``_MicroBatchOutputMerger`` restores sample order from the plan indices, so any
    execution order is observation-safe.
    """
    if config.micro_batch_order == 'none' or len(plan) < 2:
        return plan
    ordered = sorted(
        plan,
        key=lambda indices: (-_batch_cost(indices, lengths, padding_free), indices[0]),
    )
    if config.micro_batch_order == 'ends_small':
        # Lift every second batch to the front so warm-up and cool-down run light batches
        # while the heavy ones stay in the middle.
        ordered = ordered[::2][::-1] + ordered[1::2]
    return ordered


def plan_micro_batches(
    inputs: list[dict[str, Any] | list | tuple],
    config: MicroBatchConfig,
    *,
    padding_free: bool,
    min_micro_batches: int = 1,
) -> list[list[int]]:
    """Plan contiguous fixed batches or token-packed dynamic batches.

    ``min_micro_batches`` only applies to dynamic batching. Fixed batches keep
    their configured size, with a possibly smaller final batch. ``micro_batch_order``
    orders the returned list for execution; consumers merge outputs back into sample
    order (see ``_MicroBatchOutputMerger``), so any execution order is observation-safe.
    """
    if not inputs:
        raise ValueError('cannot plan micro-batches for empty inputs')
    lengths = [sequence_length(model_input) for model_input in inputs]
    return plan_micro_batches_for_lengths(
        lengths, config, padding_free=padding_free, min_micro_batches=min_micro_batches)


def _fixed_plan(count: int, micro_batch_size: int) -> list[list[int]]:
    return [list(range(start, min(start + micro_batch_size, count))) for start in range(0, count, micro_batch_size)]


def plan_micro_batches_for_lengths(
    lengths: list[int],
    config: MicroBatchConfig,
    *,
    padding_free: bool,
    min_micro_batches: int = 1,
) -> list[list[int]]:
    """Same as :func:`plan_micro_batches`, for samples given by their sequence lengths."""
    if not lengths:
        raise ValueError('cannot plan micro-batches for empty inputs')
    if not config.dynamic_batching:
        return _reorder_micro_batches(_fixed_plan(len(lengths), config.micro_batch_size), lengths, config, padding_free)
    if min_micro_batches <= 0 or min_micro_batches > len(lengths):
        raise ValueError(f'invalid min_micro_batches={min_micro_batches} for {len(lengths)} inputs')
    capacity = config.max_tokens_per_micro_batch
    oversized = [length for length in lengths if length > capacity]
    if oversized:
        raise ValueError(f'sequence length {max(oversized)} exceeds max_tokens_per_micro_batch={capacity}')
    if config.packing_algorithm == 'ffd':
        plan = _ffd_allocate(lengths, config, padding_free, min_micro_batches)
    else:
        plan = _kk_allocate(lengths, config, padding_free, min_micro_batches)
    return _reorder_micro_batches(plan, lengths, config, padding_free)


def plan_micro_batches_contiguous(
    lengths: list[int],
    config: MicroBatchConfig,
    *,
    padding_free: bool,
    min_micro_batches: int = 1,
) -> list[list[int]]:
    """Order-preserving token packing: contiguous runs of the input order.

    Unlike ``ffd``/``kk`` (arbitrary regrouping), each group keeps the input row order and respects
    both caps (``micro_batch_size`` rows and the token budget); groups can be split further —
    splitting preserves order and caps — to reach ``min_micro_batches`` exactly. Megatron's
    consumers are stride- and order-sensitive, hence contiguous runs.
    """
    if not lengths:
        raise ValueError('cannot plan micro-batches for empty inputs')
    if min_micro_batches <= 0 or min_micro_batches > len(lengths):
        raise ValueError(f'invalid min_micro_batches={min_micro_batches} for {len(lengths)} inputs')
    capacity = config.max_tokens_per_micro_batch
    oversized = [length for length in lengths if length > capacity]
    if oversized:
        raise ValueError(f'sequence length {max(oversized)} exceeds max_tokens_per_micro_batch={capacity}')
    groups: list[list[int]] = []
    for index in range(len(lengths)):
        if groups and _fits(groups[-1], index, lengths, config, padding_free):
            groups[-1].append(index)
        else:
            groups.append([index])
    while len(groups) < min_micro_batches:
        # Split the largest group in half: both halves stay within the row and token caps
        # (splitting never adds members) and the concatenated row order is unchanged.
        target = max(range(len(groups)), key=lambda group: len(groups[group]))
        if len(groups[target]) < 2:
            raise ValueError(f'cannot reach min_micro_batches={min_micro_batches} with {len(lengths)} inputs')
        mid = len(groups[target]) // 2
        groups[target:target + 1] = [groups[target][:mid], groups[target][mid:]]
    return groups


def plan_contiguous_micro_batches(inputs, config, *, variable_seq_lengths, padding_free, dp_group):
    """Plan token-budget micro-batches whose counts agree across model DP ranks."""
    lengths = [sequence_length(model_input) for model_input in inputs]
    uniform_rows = variable_seq_lengths or len(set(lengths)) == 1

    def plan_fn(min_micro_batches):
        if not uniform_rows:
            raise ValueError('dynamic_batching pads each micro-batch to its own max length, so differing row '
                             f'lengths {sorted(set(lengths))} require variable_seq_lengths=True.')
        return plan_micro_batches_contiguous(
            lengths, config, padding_free=padding_free, min_micro_batches=min_micro_batches)

    if dist.get_world_size(dp_group) == 1:
        return plan_fn(1)
    return agree_micro_batch_count(plan_fn, config=config, dp_group=dp_group, input_count=len(inputs))


def agree_micro_batch_count(
    plan_fn: Callable[[int], list[list[int]]],
    *,
    config: MicroBatchConfig,
    dp_group,
    input_count: int,
) -> list[list[int]]:
    """All-gather local micro-batch counts until every DP rank agrees on one number.

    Every DP rank must execute the same number of micro-batches (grad all-reduce / schedules
    iterate per rank). ``plan_fn(min_micro_batches)`` may raise; the error is carried through the
    collective (a rank-local raise would hang peers). Dynamic configs lift every rank to the
    largest count; fixed configs cannot lift, so a mismatch is an input-distribution error.
    """
    min_micro_batches = 1
    while True:
        try:
            plan = plan_fn(min_micro_batches)
            planning_error = None
        except Exception as exc:
            plan = None
            planning_error = f'{type(exc).__name__}: {exc}'
        local_state = {
            'micro_batch_count': len(plan) if plan is not None else None,
            'input_count': input_count,
            'error': planning_error,
        }
        states = [None] * dist.get_world_size(dp_group)
        dist.all_gather_object(states, local_state, group=dp_group)
        errors = [f'rank {rank}: {state["error"]}' for rank, state in enumerate(states) if state['error'] is not None]
        if errors:
            raise RuntimeError('micro-batch planning failed on one or more model DP ranks: ' + '; '.join(errors))
        counts = [state['micro_batch_count'] for state in states]
        if all(count == len(plan) for count in counts):
            return plan
        if not config.dynamic_batching:
            raise ValueError(f'fixed micro-batch counts differ across model DP ranks ({counts}); distribute inputs so '
                             'all ranks execute the same number of non-empty micro-batches.')
        min_micro_batches = max(counts)
        if any(min_micro_batches > state['input_count'] for state in states):
            raise ValueError('model DP ranks cannot execute the same number of non-empty micro-batches; '
                             'make the input batch divisible by the model data-parallel size')


def equalize_packed_micro_batch_plan(
    row_count: int,
    micro_batch_size: int,
    *,
    dp_group,
    packed: bool,
    variable_length_ok: bool,
) -> list[list[int]] | None:
    """Equalize the fixed-stride micro-batch count of a (possibly packed) batch across model DP ranks.

    Unequal counts deadlock per-micro-batch collectives (MoE dispatch, grad all-reduce). Returns
    ``None`` when every rank already agrees, else a balanced contiguous plan of ``max(counts)``
    groups: covers every row once, keeps input order, never exceeds ``micro_batch_size`` rows per
    group, no dummy micro-batches. When equalization needs dummy data, every rank raises the same
    error from the gathered state (never rank-locally).
    """
    local_count = math.ceil(row_count / micro_batch_size)
    state = {'count': local_count, 'rows': row_count, 'packed': bool(packed)}
    states = [None] * dist.get_world_size(dp_group)
    dist.all_gather_object(states, state, group=dp_group)
    counts = [gathered['count'] for gathered in states]
    if all(count == counts[0] for count in counts):
        return None
    target = max(counts)
    if not (variable_length_ok or any(gathered['packed'] for gathered in states)):
        raise ValueError(f'fixed micro-batch counts differ across model DP ranks ({counts}); distribute inputs so '
                         'all ranks execute the same number of non-empty micro-batches.')
    if any(target > gathered['rows'] for gathered in states):
        raise ValueError(f'packed micro-batch counts {counts} cannot be equalized to {target} without dummy '
                         f'micro-batches (rank row counts {[gathered["rows"] for gathered in states]}); make the '
                         'packed input distribution divisible by the model data-parallel size.')
    base, extra = divmod(row_count, target)
    plan = []
    start = 0
    for index in range(target):
        size = base + (1 if index < extra else 0)
        plan.append(list(range(start, start + size)))
        start += size
    return plan


def select_batch(value: Any, indices: list[int], batch_size: int) -> Any:
    if isinstance(value, dict):
        return {key: select_batch(item, indices, batch_size) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # A matching outer length is already sample-aligned; 2-D entries may be per-sample logits.
        if len(value) == batch_size:
            return [value[index] for index in indices] if isinstance(value, list) else tuple(value[index]
                                                                                             for index in indices)
        # Per-token rows may arrive grouped per micro-batch / DP rank ([rows, tokens] each); index
        # them by sample only once every group is split into its rows.
        from twinkle.utils.rl_tensor_utils import flatten_row_groups
        value = flatten_row_groups(value)
        if isinstance(value, list):
            return [value[index] for index in indices] if len(value) == batch_size else value
        return tuple(value[index] for index in indices) if len(value) == batch_size else value
    if hasattr(value, 'shape') and len(value.shape) > 0 and value.shape[0] == batch_size:
        return value[indices]
    return value


def slice_loss_kwargs(loss_instance, inputs, kwargs, plan, *, batch_size=None):
    """Slice loss inputs by an explicit execution plan."""
    if not plan or any(not indices for indices in plan):
        raise ValueError('slice_loss_kwargs requires a non-empty execution plan')
    batch_size = len(inputs) if batch_size is None else batch_size
    outputs = [loss_instance.micro_batch_kwargs(kwargs, indices, batch_size) for indices in plan]
    if precollated_sample_counts(inputs) is not None:
        for micro_kwargs in outputs:
            if 'ref_logps' in micro_kwargs:
                value = micro_kwargs['ref_logps']
                if isinstance(value, list) and len(value) == 1:
                    micro_kwargs['ref_logps'] = value[0]
    return outputs


def global_loss_normalizer(local_normalizer, dp_group, device, cp_size=1):
    """Sum an additive loss denominator over data-parallel ranks."""
    normalizer = torch.as_tensor(float(local_normalizer) / cp_size, device=device, dtype=torch.float32)
    if dp_group is not None and dist.get_world_size(dp_group) > 1:
        dist.all_reduce(normalizer, op=dist.ReduceOp.SUM, group=dp_group)
    return normalizer


def prepare_sample_mean_loss(inputs, loss_instance, plan, micro_batch_size, forward_only, dp_group):
    """Resolve the execution plan and training weights for sample-mean losses."""
    loss_plan = fixed_or_explicit_micro_batch_plan(plan, len(inputs), micro_batch_size)
    scales = None
    if not forward_only and loss_instance.sample_mean_micro_batches:
        scales = sample_mean_micro_batch_scales(inputs, loss_instance, loss_plan, dp_group)
    return loss_plan, scales


def sample_mean_micro_batch_scales(inputs, loss_instance, plan, dp_group=None):
    """Weight sample-mean micro-batches so a DP average is the global sample mean."""
    weighted = loss_instance.sample_mean_micro_batches
    counts = precollated_sample_counts(inputs) if weighted else None
    local_total = sum(counts) if counts is not None else len(inputs)
    if weighted and local_total <= 0:
        raise ValueError('sample-mean micro-batches must contain at least one sample')
    scales = [loss_instance.micro_batch_scale(inputs, indices) for indices in plan]
    if not weighted or dp_group is None or dist.get_world_size(dp_group) == 1:
        return scales
    world_size = dist.get_world_size(dp_group)
    totals = [None] * world_size
    dist.all_gather_object(totals, local_total, group=dp_group)
    global_total = sum(totals)
    if global_total <= 0:
        raise ValueError('sample-mean micro-batches must contain at least one sample across DP ranks')
    correction = local_total * world_size / global_total
    return [scale * correction for scale in scales]


def micro_batch_config_for_precollated(inputs, config):
    """Give each precollated package its own micro-batch when no explicit config exists."""
    if config is None and len(inputs) > 1 and all(is_precollated_batch(item) for item in inputs):
        return MicroBatchConfig(micro_batch_size=1)
    return config


def fixed_or_explicit_micro_batch_plan(plan, count, micro_batch_size):
    """Return an explicit plan or derive fixed contiguous groups over ``count`` inputs."""
    if plan is not None:
        return plan
    if micro_batch_size is None or micro_batch_size <= 0:
        raise ValueError('micro_batch_size must be positive when the execution plan is unset')
    return [list(range(start, min(start + micro_batch_size, count))) for start in range(0, count, micro_batch_size)]


def normalized_global_loss(loss_instance, inputs, optimizer_config, device):
    """Compute the DP-shared loss denominator for a mean-reduced batch loss."""
    local_normalizer = loss_instance.batch_normalizer(inputs)
    if local_normalizer is None:
        local_normalizer = 1.0
    optimizer_config._ensure_dp_group()
    return global_loss_normalizer(local_normalizer, optimizer_config._dp_group, device)


def auxiliary_micro_batch_scales(inputs, outputs, plan, optimizer_config, loss_key=None):
    """Compute loss weights when forward outputs carry an auxiliary loss."""
    if not any(output.get('aux_loss') is not None for output in outputs):
        return None
    loss_instance = optimizer_config.get_loss(loss_key)
    return [loss_instance.micro_batch_scale(inputs, indices) for indices in plan]


def merge_plan_for_precollated_batches(inputs, outputs, plan):
    """Expand package-level plan indices to the sample rows returned by each package."""
    if not inputs or not all(is_precollated_batch(item) for item in inputs):
        return plan
    merge_plan = []
    offset = 0
    for output in outputs:
        sample_output = next(output[key] for key in ('logps', 'values', 'entropies', 'logits', 'embeddings')
                             if output.get(key) is not None)
        batch_size = len(sample_output)
        merge_plan.append(list(range(offset, offset + batch_size)))
        offset += batch_size
    return merge_plan


def plan_transformers_micro_batches(inputs, config, optimizer_config):
    """Plan local micro-batches and agree on the count across model DP ranks."""
    processor = optimizer_config.processor
    assert isinstance(processor, InputProcessor), 'Set a correct `InputProcessor` before forwarding'
    if inputs and all(is_precollated_batch(item) for item in inputs):
        return [[index] for index in range(len(inputs))]
    optimizer_config._ensure_dp_group()
    dp_group = optimizer_config._dp_group
    if dp_group is None:
        return plan_micro_batches(inputs, config, padding_free=processor.padding_free)
    return agree_micro_batch_count(
        lambda min_micro_batches: plan_micro_batches(
            inputs, config, padding_free=processor.padding_free, min_micro_batches=min_micro_batches),
        config=config,
        dp_group=dp_group,
        input_count=len(inputs))


def merge_micro_batch_outputs(
    outputs: list[dict[str, Any]],
    plan: list[list[int]],
    *,
    task: str = 'causal_lm',
    micro_batch_scales: list[float] | None = None,
) -> dict[str, Any]:
    """Restore sample outputs and reduce auxiliary loss with explicit training scales."""
    merger = _MicroBatchOutputMerger(plan)
    return merger.merge(outputs, task=task, micro_batch_scales=micro_batch_scales)


class _MicroBatchOutputMerger:
    """Keep sample ordering shared across field-specific and recursive merge operations."""

    def __init__(self, plan):
        if not plan or any(not indices for indices in plan):
            raise ValueError('outputs must match a non-empty micro-batch plan')
        merged_sample_indices = [index for indices in plan for index in indices]
        if sorted(merged_sample_indices) != list(range(len(merged_sample_indices))):
            raise ValueError('micro-batch plan must cover every sample exactly once')
        self.plan = plan
        self.restore_order_indices = sorted(range(len(merged_sample_indices)), key=merged_sample_indices.__getitem__)

    @staticmethod
    def _invalid(path, reason):
        raise ValueError(f'{path}: {reason}')

    def merge(self, outputs, *, task, micro_batch_scales):
        if not outputs or len(outputs) != len(self.plan):
            raise ValueError('outputs must match a non-empty micro-batch plan')
        if any(set(output) != set(outputs[0]) for output in outputs):
            self._invalid('outputs', 'inconsistent output keys across micro-batches')
        # Tasks whose forward output is already reduced per sample carry no sequence axis to merge
        # along (registry's ``token_level_labels=False``: pooled heads plus per-question decision scores).
        pooled = not get_task_spec(task).token_level_labels
        known_sequence_dims = {
            'logps': (1, ),
            'values': (1, ),
            'entropies': (1, ),
            'logits': () if pooled else (1, ),
            'embeddings': (),
            'routed_experts': (1, ),
        }
        return {
            field: self._merge_field(field, [output[field]
                                             for output in outputs], known_sequence_dims, micro_batch_scales)
            for field in outputs[0]
        }

    def _merge_field(self, field, values, known_sequence_dims, micro_batch_scales):
        path = f'outputs.{field}'
        if field == 'aux_loss':
            return self._reduce_aux_loss(values, path, micro_batch_scales)
        if field in ('past_key_values', 'cache'):
            if any(value is not None for value in values):
                self._invalid(path, 'forward_only expects None')
            return None
        if field in known_sequence_dims:
            return self._merge_values(values, path, known_sequence_dims[field])
        return self._merge_values(values, path)

    @staticmethod
    def _reduce_aux_loss(values, path, micro_batch_scales):
        import torch

        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f'{path}: inconsistent optional outputs across micro-batches')
        if micro_batch_scales is None or len(micro_batch_scales) != len(values):
            raise ValueError(f'{path}: one training scale per micro-batch is required')
        if any(not isinstance(value, (int, float, torch.Tensor)) or (
                isinstance(value, torch.Tensor) and value.ndim != 0) for value in values):
            raise ValueError(f'{path}: expected scalar auxiliary losses')
        return sum(value * scale for value, scale in zip(values, micro_batch_scales, strict=False))

    def _merge_values(self, values, path, sequence_dims=None):
        import torch

        first = values[0]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            self._invalid(path, 'inconsistent optional outputs across micro-batches')
        if any(type(value) is not type(first) for value in values):
            self._invalid(path, 'inconsistent output types across micro-batches')
        if isinstance(first, torch.Tensor):
            return self._merge_tensors(values, path, sequence_dims)
        if isinstance(first, dict):
            return self._merge_dicts(values, path, sequence_dims)
        if isinstance(first, tuple):
            return self._merge_tuples(values, path, sequence_dims)
        if isinstance(first, str):
            # Constant metadata (frame declarations, fingerprints) agrees across micro-batches
            # or the merge is invalid -- it never becomes a per-sample list.
            if any(value != first for value in values):
                self._invalid(path, 'constant output values must agree across micro-batches')
            return first
        if isinstance(first, torch.nn.Module):
            # outputs['lm_head'] is a per-forward handle on the shared model (fused-CE patch), not a
            # per-sample channel: every micro-batch must carry the SAME module object; pass it through.
            if any(value is not first for value in values):
                self._invalid(path, 'module handles must be the same object across micro-batches')
            return first
        if isinstance(first, list):
            return self._merge_sample_lists(values, path)
        self._invalid(path, f'unsupported micro-batch output type: {type(first).__name__}')

    def _merge_tensors(self, values, path, sequence_dims):
        from twinkle.utils import pad_and_stack_tensors

        first = values[0]
        if first.ndim == 0:
            self._invalid(path, 'scalar forward outputs require an explicit reduction rule')
        if any(value.ndim != first.ndim or value.dtype != first.dtype or value.device != first.device
               for value in values):
            self._invalid(path, 'tensor rank, dtype and device must agree across micro-batches')
        if any(value.shape[0] != len(indices) for value, indices in zip(values, self.plan, strict=False)):
            self._invalid(path,
                          f'expected a sample dimension matching the plan; got {[tuple(v.shape) for v in values]}')
        # Known fields specify their sequence axes; unknown tensors use generic padding.
        padding_dims = tuple(range(1, first.ndim)) if sequence_dims is None else sequence_dims
        for dim in range(1, first.ndim):
            if dim not in padding_dims and any(value.shape[dim] != first.shape[dim] for value in values):
                self._invalid(path, f'non-sequence dimension {dim} must agree across micro-batches')
        combined = pad_and_stack_tensors(values, pad_value=0)
        return combined[self.restore_order_indices]

    def _merge_dicts(self, values, path, sequence_dims):
        first = values[0]
        if any(set(value) != set(first) for value in values):
            self._invalid(path, 'inconsistent output keys across micro-batches')
        return {
            key: self._merge_values([value[key] for value in values], f'{path}.{key}', sequence_dims)
            for key in first
        }

    def _merge_tuples(self, values, path, sequence_dims):
        if any(len(value) != len(values[0]) for value in values):
            self._invalid(path, 'tuple lengths must agree across micro-batches')
        return tuple(
            self._merge_values([value[index] for value in values], f'{path}[{index}]', sequence_dims)
            for index in range(len(values[0])))

    def _merge_sample_lists(self, values, path):
        if any(len(value) != len(indices) for value, indices in zip(values, self.plan, strict=False)):
            self._invalid(path, 'output list does not match micro-batch sample counts')
        flattened = [item for value in values for item in value]
        return [flattened[index] for index in self.restore_order_indices]

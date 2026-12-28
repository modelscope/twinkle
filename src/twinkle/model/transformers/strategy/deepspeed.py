# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch.nn as nn
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from typing import Any, Dict, Literal, Mapping, Optional

from twinkle.model.state_dict_utils import collect_local_state, key_belongs_to_adapter
from twinkle.patch import apply_context, apply_patch
# Re-export for convenience
from twinkle.patch.deepspeed_patches import DeepSpeedLeafModulesPatch  # noqa: F401
from twinkle.patch.deepspeed_patches import (DeepSpeedHookReorderPatch, DeepSpeedModulesToSavePatch,
                                             DeepSpeedParamWrapperPatch)
from twinkle.utils.framework import Torch
from .base import TransformerStrategyBase

_OFFLOAD_BUFFER = '_offload_buffer'

#: Byte budget of one ZeRO-3 read scope during a weight publication.
_READ_CHUNK_BYTES = 1 << 30


def _is_zero_optimizer(obj) -> bool:
    """A ZeRO optimizer owns ``offload_states`` / ``reload_states``. A torch Adam does not."""
    return obj is not None and hasattr(obj, 'offload_states') and hasattr(obj, 'reload_states')


def _resolve_zero(model, optimizer):
    """The ZeRO optimizer behind an Accelerate wrapper, the object itself, or the engine."""
    candidates = []
    if optimizer is not None:
        candidates.append(getattr(optimizer, 'optimizer', None))
        candidates.append(optimizer)
    candidates.append(getattr(model, 'optimizer', None))
    for candidate in candidates:
        if _is_zero_optimizer(candidate):
            return candidate
    return None


def _resolve_engine(model):
    """The DeepSpeedEngine to checkpoint through: the prepared model itself, or behind a wrapper.

    Do not use ``unwrap_model`` here: it peels the engine OFF, so ``engine.save_checkpoint``
    on its result reaches the base model and raises.
    """
    from deepspeed.runtime.engine import DeepSpeedEngine

    candidate = model
    while candidate is not None:
        if isinstance(candidate, DeepSpeedEngine):
            return candidate
        candidate = getattr(candidate, 'module', None)
    raise ValueError(f'DeepSpeed engine checkpointing needs the DeepSpeedEngine, got {type(model).__name__} -- the '
                     'model was not prepared by the DeepSpeed strategy.')


def _offload_parameters(module) -> bool:
    """4.x placement: ZeRO-3 keeps the shard on ``ds_tensor``; everyone else uses ``param.data``."""
    import torch

    moved = False
    for param in module.parameters():
        target = getattr(param, 'ds_tensor', None)
        if not torch.is_tensor(target):
            target = param
        if target.numel() > 0 and target.device.type != 'cpu':
            target.data = target.data.to('cpu', non_blocking=False)
            moved = True
        grad = getattr(param, 'grad', None)
        if torch.is_tensor(grad) and grad.numel() > 0 and grad.device.type != 'cpu':
            # Rebind storage. Assigning param.grad rejects a CPU tensor while param stays on GPU,
            # which is the ZeRO-3 case: the shard moved, the parameter object did not.
            grad.data = grad.data.to('cpu', non_blocking=False)
            moved = True
    return moved


def _reload_parameters(module, device) -> None:
    import torch

    for param in module.parameters():
        target = getattr(param, 'ds_tensor', None)
        if not torch.is_tensor(target):
            target = param
        if target.numel() > 0 and target.device.type == 'cpu':
            target.data = target.data.to(device, non_blocking=False)
        grad = getattr(param, 'grad', None)
        if torch.is_tensor(grad) and grad.numel() > 0 and grad.device.type == 'cpu':
            grad.data = grad.data.to(device, non_blocking=False)


_NO_INSTANCE_ATTR = object()


def _lp_buffer_params(zero, module):
    """The parameters the flat lp buffer spans, or None when it spans every module parameter.

    ZeRO-3 names that list ``fp16_groups`` and ZeRO-1/2 ``bit16_groups``; both hold only the trainable
    partition, so adapter tuning leaves the frozen base outside the buffer. ``reload_states`` remaps
    the list it defragmented from, while ``offload_states`` remaps every module parameter, so the two
    disagree and the remap walks off the end of the buffer.
    """
    groups = getattr(zero, 'fp16_groups', None)
    if groups is None:
        groups = getattr(zero, 'bit16_groups', None)
    if groups is None:
        return None
    covered = [param for sub_group in groups for param in sub_group]
    covered_ids = {id(param) for param in covered}
    if all(id(param) in covered_ids for param in module.parameters()):
        return None
    return covered


@contextmanager
def _offload_param_view(module, params):
    """Present ``params`` as the module's parameter list for the duration of the call."""
    if params is None:
        yield
        return
    saved = module.__dict__.get('parameters', _NO_INSTANCE_ATTR)
    module.parameters = lambda recurse=True: iter(params)
    try:
        yield
    finally:
        if saved is _NO_INSTANCE_ATTR:
            del module.parameters
        else:
            module.parameters = saved


def _state_owner(zero, optimizer):
    """Adam moments live on the inner torch optimizer once ZeRO has wrapped it."""
    if zero is not None:
        inner = getattr(zero, 'optimizer', None)
        if inner is not None and hasattr(inner, 'state'):
            return inner
    return optimizer


def _offload_optimizer_tensors(optimizer) -> bool:
    """Point each GPU state tensor at a CPU buffer."""
    import torch

    if optimizer is None or not hasattr(optimizer, 'state'):
        return False
    moved = False
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if key.endswith(_OFFLOAD_BUFFER) or not torch.is_tensor(value):
                continue
            if value.numel() == 0 or value.device.type == 'cpu':
                continue
            buf_key = f'{key}{_OFFLOAD_BUFFER}'
            buf = state.get(buf_key)
            if not torch.is_tensor(buf) or buf.shape != value.shape or buf.dtype != value.dtype:
                buf = torch.empty_like(value, device='cpu')
                state[buf_key] = buf
            buf.copy_(value, non_blocking=False)
            value.data = buf
            moved = True
    return moved


def _reload_optimizer_tensors(optimizer, device) -> None:
    import torch

    if optimizer is None or not hasattr(optimizer, 'state') or device is None:
        return
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if key.endswith(_OFFLOAD_BUFFER) or not torch.is_tensor(value):
                continue
            buf = state.get(f'{key}{_OFFLOAD_BUFFER}')
            if torch.is_tensor(buf):
                value.data = buf.to(device, non_blocking=False)


def _offload_flats(flats):
    """Rebind ZeRO fp32 master flats at CPU buffers. ``None`` slots were already on CPU."""
    import torch

    saved = []
    moved = False
    for tensor in flats:
        if not torch.is_tensor(tensor) or tensor.numel() == 0 or tensor.device.type == 'cpu':
            saved.append(None)
            continue
        buf = torch.empty_like(tensor, device='cpu')
        buf.copy_(tensor, non_blocking=False)
        tensor.data = buf
        saved.append(buf)
        moved = True
    return saved if moved else None


def _reload_flats(flats, saved, device) -> None:
    import torch

    if device is None:
        return
    for tensor, buf in zip(flats, saved, strict=False):
        if buf is None or not torch.is_tensor(tensor):
            continue
        tensor.data = buf.to(device, non_blocking=False)


def _select_offload(zero, *, offload_model: bool, offload_optimizer: bool):
    """Which ZeRO buffers ``offload_states`` may move, and whether Adam must be moved by hand.

    Stage 3 refuses ``hp_params`` / ``optim_states`` unless the inner optimizer is FusedAdam.
    A JSON ``offload_param`` / ``offload_optimizer`` piece already on CPU is left alone.
    """
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum as Kind

    include = set()
    manual_optim = False
    params_on_gpu = not getattr(zero, 'offload_param', False)
    optim_on_gpu = not (getattr(zero, 'cpu_offload', False) or getattr(zero, 'offload_optimizer', False))
    if offload_model and params_on_gpu:
        include.update({Kind.lp_params, Kind.lp_grads, Kind.contiguous_grad_buffer})
    if offload_optimizer and optim_on_gpu:
        stage3 = hasattr(zero, 'fp32_partitioned_groups_flat')
        fused = type(getattr(zero, 'optimizer', None)).__name__ == 'FusedAdam'
        if stage3 and not fused:
            manual_optim = True
        else:
            include.update({Kind.hp_params, Kind.optim_states})
    return include, manual_optim


@contextmanager
def _clip_coefficient_probe(optimizer):
    """Record the engine's own clip inputs per ``unscale_and_clip_grads`` call.

    Mirror DeepSpeed's ``combined_scale`` expression from the same live attributes and the actual
    ``total_norm`` argument, in the same arithmetic order, as fp64 Python floats. An overflow step
    skips the clip call entirely, leaving the list empty.
    """
    import torch

    records = []
    original = getattr(optimizer, 'unscale_and_clip_grads', None)
    if original is None:
        yield records
        return

    def wrapped(*args, **kwargs):
        total_norm = args[-1] if args else kwargs['total_norm']
        loss_scale = optimizer.loss_scale
        clip_grad = optimizer.clip_grad
        combined_scale = loss_scale
        if clip_grad > 0.:
            clip = ((total_norm / loss_scale) + 1e-6) / clip_grad
            clip = torch.clamp(clip, min=1.0)
            combined_scale = clip * loss_scale
        records.append({
            'scaled_global_grad_norm': float(total_norm),
            'combined_scale': float(combined_scale),
        })
        return original(*args, **kwargs)

    optimizer.unscale_and_clip_grads = wrapped
    try:
        yield records
    finally:
        optimizer.unscale_and_clip_grads = original


class DeepSpeedStrategy(TransformerStrategyBase):
    """A training strategy backed by HuggingFace accelerate + DeepSpeed.

    Args:
        mixed_precision: Mixed precision type.
        deepspeed_config: DeepSpeed config dict. If ``None``, a minimal
            ZeRO-2 config is used.
        device_mesh: Model device mesh (unused by DeepSpeed but kept for
            interface parity with other strategies).
        zero3_init: Partition parameters during ``from_pretrained`` (accelerate's default for
            ZeRO-3). Set ``False`` when the loader must see full parameters while loading, e.g. to
            pin a frozen host table before it gets flattened; ``wrap_model`` then partitions after
            ``prepare_model_for_training`` has run.
    """

    def __init__(
        self,
        mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
        deepspeed_config: Optional[Dict[str, Any]] = None,
        device_mesh=None,
        zero3_init: bool = True,
    ):
        from accelerate import Accelerator
        from accelerate.utils import InitProcessGroupKwargs

        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision

        config = deepspeed_config or {'zero_optimization': {'stage': 2}}
        self._deepspeed_plugin = self._build_plugin(config, zero3_init)

        self.accelerator = Accelerator(
            deepspeed_plugin=self._deepspeed_plugin,
            mixed_precision=mixed_precision,
            kwargs_handlers=[
                InitProcessGroupKwargs(
                    timeout=timedelta(seconds=int(os.environ.get('TWINKLE_DIST_TIMEOUT_SECONDS', '7200')), ), ),
            ],
        )

    # -- plugin construction ------------------------------------------------

    def fill_auto(self, micro_batch_size: int, gradient_accumulation_steps: int) -> None:
        """Resolve the config's ``"auto"`` placeholders with the caller's real batch geometry.

        twinkle runs neither HF Trainer nor a dataloader-bearing ``prepare``, so unresolved
        placeholders would reach DeepSpeed as raw strings and crash its batch assertion.
        Idempotent: a later call with the same geometry is a no-op.
        """
        import torch.distributed as dist

        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        cfg = self._deepspeed_plugin.deepspeed_config
        if not isinstance(cfg, dict):
            cfg = getattr(cfg, 'config', cfg)
        replacements = {
            'train_micro_batch_size_per_gpu': micro_batch_size,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'train_batch_size': world_size * micro_batch_size * gradient_accumulation_steps,
        }
        for key, value in replacements.items():
            if cfg.get(key) == 'auto':
                cfg[key] = value

    @staticmethod
    def _build_plugin(config: Dict[str, Any], zero3_init: bool = True):
        """Build a ``DeepSpeedPlugin`` from a raw config dict.

        Uses ``HfTrainerDeepSpeedConfig`` when available so that ``"auto"``
        values are resolved; falls back to a plain dict otherwise.

        ``zero3_init`` is passed explicitly: accelerate otherwise defaults it to ``is_zero3()``,
        which would silently bypass the deferred-partition path this strategy implements.
        """
        from accelerate.utils import DeepSpeedPlugin

        try:
            from transformers.integrations.deepspeed import HfTrainerDeepSpeedConfig

            hf_ds_config = HfTrainerDeepSpeedConfig(config)
            return DeepSpeedPlugin(hf_ds_config=hf_ds_config, zero3_init_flag=zero3_init)
        except ImportError:
            return DeepSpeedPlugin(hf_ds_config=config, zero3_init_flag=zero3_init)

    # -- state queries ------------------------------------------------------

    def is_zero_stage(self, stage: int) -> bool:
        cfg = self._deepspeed_plugin.deepspeed_config
        if not isinstance(cfg, dict):
            cfg = getattr(cfg, 'config', {})
        return cfg.get('zero_optimization', {}).get('stage', 0) == stage

    @property
    def zero_stage(self) -> int:
        cfg = self._deepspeed_plugin.deepspeed_config
        if not isinstance(cfg, dict):
            cfg = getattr(cfg, 'config', {})
        return cfg.get('zero_optimization', {}).get('stage', 0)

    def param_lane_status(self) -> str:
        cfg = self._deepspeed_plugin.deepspeed_config
        if not isinstance(cfg, dict):
            cfg = getattr(cfg, 'config', {})
        zero = cfg.get('zero_optimization') or {}
        # Presets keep offload_* present with device 'none' when offload is off; a truthy
        # dict alone does not mean CPU offload (same reading as swift's deepspeed_cpu_offload).
        offload = any((zero.get(key) or {}).get('device') == 'cpu' for key in ('offload_param', 'offload_optimizer'))
        if offload:
            return 'stale_view'
        if zero.get('stage', 0) == 3:
            return 'partitioned'
        return 'authoritative'

    # -- twinkle Strategy interface -----------------------------------------

    def pretrained_load_context(self):
        """Context manager for loading pretrained weights: ``deepspeed.zero.Init`` under ZeRO-3
        (partition during ``from_pretrained``); no special context for ZeRO-1/2."""
        if self.is_zero_stage(3):
            if not self._deepspeed_plugin.is_zero3_init_enabled():
                return self._deferred_zero3_context()

            import deepspeed

            cfg = self._deepspeed_plugin.deepspeed_config
            if not isinstance(cfg, dict):
                cfg = getattr(cfg, 'config', cfg)
            return deepspeed.zero.Init(config_dict_or_path=cfg)
        return nullcontext()

    @contextmanager
    def _deferred_zero3_context(self):
        """Suppress Transformers' own zero.Init while the loader needs full parameters."""
        from transformers.integrations import deepspeed as hf_deepspeed

        # The active config can belong to another plugin or an enclosing load context.
        previous = hf_deepspeed._hf_deepspeed_config_weak_ref
        hf_deepspeed.unset_hf_deepspeed_config()
        try:
            yield
        finally:
            hf_deepspeed._hf_deepspeed_config_weak_ref = previous

    def wrap_model(self, model, *args):
        """Wrap model with DeepSpeed via ``accelerator.prepare``.

        Patch ordering: DeepSpeedLeafModulesPatch and DeepSpeedModulesToSavePatch (permanent),
        then DeepSpeedHookReorderPatch and DeepSpeedParamWrapperPatch (active only during
        ``accelerator.prepare``; the wrapper restores originals on exit).
        """
        if self.is_zero_stage(3):
            self._force_reentrant_gradient_checkpointing(model)
            if not self._deepspeed_plugin.is_zero3_init_enabled():
                import deepspeed

                # Partition after the loader has placed frozen host tables. Init only moves parameters.
                deepspeed.zero.Init(module=model, config_dict_or_path=self._deepspeed_plugin.deepspeed_config)
                model.to(self.accelerator.device)
        apply_patch(model, DeepSpeedLeafModulesPatch)
        apply_patch(model, DeepSpeedModulesToSavePatch)

        with apply_context(model, DeepSpeedHookReorderPatch):
            with apply_context(model, DeepSpeedParamWrapperPatch):
                return self.accelerator.prepare(model, *args)

    def _force_reentrant_gradient_checkpointing(self, model) -> None:
        """Under ZeRO-3, switch an enabled gradient checkpointing to ``use_reentrant=True``.

        The non-reentrant variant validates recomputed saved-tensor metadata, which ZeRO-3's
        ``LinearFunctionForZeroStage3`` fails (it saves the gathered weight but recompute finds
        the partitioned ``[0]``-shaped parameter). Other kwargs are preserved; idempotent.
        """
        if not getattr(model, 'is_gradient_checkpointing', False):
            return
        module = next((m for m in model.modules() if getattr(m, 'gradient_checkpointing', False)), None)
        keywords = dict(getattr(getattr(module, '_gradient_checkpointing_func', None), 'keywords', None) or {})
        if keywords.get('use_reentrant'):
            return
        keywords['use_reentrant'] = True
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=keywords)
        from twinkle.utils import get_logger

        get_logger().info('ZeRO-3: switched gradient checkpointing to use_reentrant=True '
                          '(non-reentrant recompute sees partitioned parameters).')

    def optimizer_checkpoint_exists(self, output_dir: str) -> bool:
        # ``engine.save_checkpoint`` records the tag it wrote in ``latest`` and puts the state under
        # that subdirectory; both halves must be there for ``engine.load_checkpoint`` to find it.
        latest = os.path.join(output_dir, 'latest')
        if not os.path.exists(latest):
            return False
        with open(latest) as handle:
            tag = handle.read().strip()
        return bool(tag) and os.path.isdir(os.path.join(output_dir, tag))

    def owns_update_step(self) -> bool:
        return True

    def engine_counters(self, model) -> Dict[str, int]:
        """The engine's own update and micro-batch counters, which decide the accumulation boundary."""
        engine = _resolve_engine(model)
        return {name: int(getattr(engine, name)) for name in ('global_steps', 'micro_steps')}

    #: Where each offload tier keeps the float32 master it actually updates: ZeRO-2 one flat partition
    #: per group, ZeRO-3 the live partitioned copies, and the saved-state form read when restoring.
    _FP32_PARTITION_ATTRS = ('single_partition_of_fp32_groups', 'fp32_partitioned_groups_flat', 'fp32_flat_groups')

    @classmethod
    def _fp32_partitions(cls, model):
        """The attribute name and the list of float32 master partitions this tier updates."""
        optimizer = getattr(_resolve_engine(model), 'optimizer', None)
        for attr in cls._FP32_PARTITION_ATTRS:
            candidate = getattr(optimizer, attr, None)
            if candidate:
                return attr, candidate
        return None, None

    def engine_master_digest(self, model, *, stepped: bool = False, step: Optional[int] = None) -> Dict[str, Any]:
        """Per-group float statistics over a sample, plus an exact fingerprint of every element.

        ``agg`` ([sum, absmax, norm], strided sample) localizes and sizes a difference; ``bits``
        (exact, whole partition) decides identity. ``TWINKLE_STEP_DELTA_PROBE_FULL_STEP`` names one
        global step whose float statistics cover every element. ``stepped`` says whether
        ``engine.step`` already ran for the step being digested.
        """
        _, partitions = self._fp32_partitions(model)
        if not partitions:
            return {}
        full_step = os.environ.get('TWINKLE_STEP_DELTA_PROBE_FULL_STEP')
        # ``global_steps`` counts completed updates: pre-step the update about to run is
        # global_steps + 1, post-step it is global_steps; an off-by-one drops the full-coverage gate.
        engine_step = _resolve_engine(model).global_steps + (0 if stepped else 1)
        at_full_step = bool(full_step) and engine_step == int(full_step)
        out = {}
        for index, group in enumerate(partitions):
            if group is None:
                continue
            flat = group.detach().flatten()
            chunks = self._full_coverage_chunks(flat.numel()) if at_full_step else 64
            stats = self._chunk_stats(flat, chunks=chunks)
            entry = {
                'agg': self._aggregate(stats),
                'chunks': chunks,
                'covered': self._coverage_complete(flat.numel(), chunks) if at_full_step else False,
                'bits': self._bits_fingerprint(flat),
                'numel': int(flat.numel()),
                # The master partition is the buffer ``adam_update`` writes; reading it here traces
                # a divergence that survives identical inputs and moment output to the destination.
                **self._buffer_identity(group),
            }
            if at_full_step:
                # Keep per-chunk sums only at the step under investigation: they turn a differing
                # chunk range into parameter names via the layout digest (list is ~chunk-count long).
                entry['chunk_sums'] = [s[0] for s in stats]
            out[str(index)] = entry
        return out

    @staticmethod
    def _buffer_identity(tensor) -> Dict[str, Any]:
        """Where a buffer physically is, beside the fingerprint of what it contains.

        Content fingerprints cannot distinguish equal values at different addresses; ``storage_ptr``
        vs ``ptr`` identifies views into one buffer, and ``pinned`` separates pinned-host from
        plain-host buffers.
        """
        identity = {
            'ptr': int(tensor.data_ptr()),
            'storage_ptr': int(tensor.untyped_storage().data_ptr()),
            'device': str(tensor.device),
            'dtype': str(tensor.dtype),
        }
        if tensor.device.type == 'cpu':
            identity['pinned'] = bool(tensor.is_pinned())
        return identity

    def engine_optim_moment_digest(self, model, optimizer=None, *, step: Optional[int] = None) -> Dict[str, Any]:
        """Per-group ``[sum, absmax, norm]`` of the Adam moments the next update will read.

        ZeRO owns the update, so ``optimizer`` / ``step`` are unused; the moments come from the
        engine's inner optimizer, keyed by the fp32 partition tensor (not by any model parameter).
        """
        import torch

        chunks = int(os.environ.get('TWINKLE_STEP_DELTA_PROBE_CHUNKS', 64))
        _, partitions = self._fp32_partitions(model)
        if not partitions:
            return {}
        inner = getattr(_resolve_engine(model).optimizer, 'optimizer', None)
        state = getattr(inner, 'state', None) or {}
        out: Dict[str, Any] = {'sources': [], 'chunks': chunks}
        for index, partition in enumerate(partitions):
            if partition is None:
                continue
            # Tensors hash by identity, and the partition tensor is itself the inner optimizer's
            # "parameter", so this is the same lookup the update performs.
            entry = state.get(partition)
            if not isinstance(entry, dict):
                continue
            step = entry.get('step')
            out[f'adam_step[{index}]'] = int(step.item()) if hasattr(
                step, 'item') else (int(step) if step is not None else None)
            # cpu_adam hands state['step'] directly to C++: a tensor restored where a fresh run holds
            # an int reaches the binding as a different type; record the type beside the value.
            out[f'adam_step_type[{index}]'] = type(step).__name__
            for moment in ('exp_avg', 'exp_avg_sq'):
                value = entry.get(moment)
                if torch.is_tensor(value):
                    name = f'{moment}[{index}]'
                    flat = value.detach().flatten()
                    stats = self._chunk_stats(flat, chunks=chunks)
                    out[name] = {
                        'agg': self._aggregate(stats),
                        'chunks': [s[0] for s in stats],
                        # Exact over every element, so an identical fingerprint means the restored moments
                        # are bit-identical rather than merely agreeing on a 0.37% sample.
                        'bits': self._bits_fingerprint(flat),
                        'numel': int(value.numel()),
                        **self._buffer_identity(value),
                    }
                    out['sources'].append(name)
        if not out['sources']:
            out['unreadable'] = ['<inner optimizer>.state[fp32_partition]']
        return out

    def engine_grad_partition_digest(self, model) -> Dict[str, Any]:
        """Per-gradient digests of the float32 gradients the offload optimizer updates from.

        Each readable gradient carries ``agg``, all-element ``bits``, ``numel`` and buffer identity.
        ZeRO-2 keeps reduced gradients in ``averaged_gradients``; ZeRO-3 exposes neither under those
        names. The names actually found are reported in ``sources`` so an unreadable tier shows as such.
        """
        import torch

        # An offload tier fills this partition with a non_blocking D2H copy; synchronize first so
        # one digest describes one instant (same guard and reason as ``_digest_parameters``).
        Torch.synchronize()

        # The default stride samples ~2.6% of a multi-billion element partition: enough to detect a
        # difference, not to bound it; the count is tunable for a denser single-investigation read.
        chunks = int(os.environ.get('TWINKLE_STEP_DELTA_PROBE_CHUNKS', 64))
        out: Dict[str, Any] = {'sources': [], 'chunks': chunks}
        attr, partitions = self._fp32_partitions(model)
        if partitions:
            for index, group in enumerate(partitions):
                grad = getattr(group, 'grad', None) if group is not None else None
                if torch.is_tensor(grad):
                    name = f'{attr}[{index}].grad'
                    flat = grad.detach().flatten()
                    stats = self._chunk_stats(flat, chunks=chunks)
                    out[name] = {
                        'agg': self._aggregate(stats),
                        'chunks': [s[0] for s in stats],
                        'bits': self._bits_fingerprint(flat),
                        'numel': int(grad.numel()),
                        # Pinned-host vs async-copy are properties of WHERE the gradient lives;
                        # only the address and pinned flag separate them, from the same run.
                        **self._buffer_identity(grad),
                    }
                    out['sources'].append(name)
        averaged = getattr(getattr(_resolve_engine(model), 'optimizer', None), 'averaged_gradients', None)
        if isinstance(averaged, dict):
            for index in sorted(averaged):
                for slot, grad in enumerate(averaged[index] or []):
                    if torch.is_tensor(grad):
                        name = f'averaged_gradients[{index}][{slot}]'
                        flat = grad.detach().flatten()
                        stats = self._chunk_stats(flat, chunks=chunks)
                        out[name] = {
                            'agg': self._aggregate(stats),
                            'chunks': [s[0] for s in stats],
                            'bits': self._bits_fingerprint(flat),
                            'numel': int(grad.numel()),
                            **self._buffer_identity(grad),
                        }
                        out['sources'].append(name)
        if not out['sources']:
            # Name the failure instead of a bare empty digest (two empty digests compare equal).
            # ZeRO-2 without offload clears the flat gradient inside step; it is only readable before.
            out['unreadable'] = list(self._FP32_PARTITION_ATTRS) + ['averaged_gradients']
        return out

    def engine_grad_partition_layout(self, model) -> Dict[str, Any]:
        """Where each parameter sits inside the flat fp32 gradient partition, per group.

        Turns a differing flat range into parameter names. Gated by its own env flag: the layout
        is identical at every step, so it is read once, not tracked per step.
        """
        if not os.environ.get('TWINKLE_STEP_DELTA_PROBE_LAYOUT'):
            return {}
        optimizer = getattr(_resolve_engine(model), 'optimizer', None)
        names = {id(param): name for name, param in model.named_parameters()}
        out: Dict[str, Any] = {}
        for index, params in enumerate(getattr(optimizer, 'params_in_partition', None) or []):
            entries = []
            offset = 0
            for param in params:
                numel = param.numel()
                entries.append([names.get(id(param), '?'), offset, numel])
                offset += numel
            out[str(index)] = {'total': offset, 'params': entries}
        return out

    def take_engine_step_probe(self) -> Dict[str, Any]:
        """The digests ``engine_backward`` recorded around ``engine.step``, consumed once."""
        return self.__dict__.pop('_engine_step_probe', {})

    def engine_backward(self, model, loss, *, sync_gradients: bool) -> None:
        """Drive the engine for one micro-batch: backward always, the update at the boundary.

        ``set_gradient_accumulation_boundary`` makes ``engine.step`` apply the update (and scale
        the loss) only at the boundary; the engine's step also clips and zeroes, so the loop's
        no-op ``step``/``zero_grad`` leave the update exactly once.
        """
        engine = _resolve_engine(model)
        engine.set_gradient_accumulation_boundary(is_boundary=sync_gradients)
        # twinkle already averaged the loss over the accumulation window, so the engine must not
        # divide by ga again (DeepSpeed engine.backward scale_wrt_gas defaults to True).
        engine.backward(loss, scale_wrt_gas=False)
        if sync_gradients:
            # Bracket the update where it happens: a digest taken in the loop's clip_grad_and_step
            # would see an already-updated master on both sides.
            probe = os.environ.get('TWINKLE_STEP_DELTA_PROBE')
            if probe:
                self.__dict__['_engine_step_probe'] = {
                    'grad_partition_pre': self.engine_grad_partition_digest(model),
                    'layout': self.engine_grad_partition_layout(model),
                    'master_pre': self.engine_master_digest(model),
                    # Read before the update, since the update overwrites the moments in place: this is
                    # the value the update is about to consume, which is the one that has to match.
                    'optim_moment_pre': self.engine_optim_moment_digest(model),
                }
            with _clip_coefficient_probe(engine.optimizer) as clip_records:
                engine.step()
            if probe:
                step_probe = self.__dict__['_engine_step_probe']
                step_probe['clip_coefficients'] = clip_records
                step_probe['master_post'] = self.engine_master_digest(model, stepped=True)
                # ZeRO-2 assigns this step's reduced gradient inside step, so the pre-step partition
                # read is the previous step's gradient; the one the update used is readable only after.
                step_probe['grad_partition_post'] = self.engine_grad_partition_digest(model)
                # Post-update moments: equal pre with unequal post means the update consumed another
                # buffer; differing ptr/storage_ptr between the readings names it.
                step_probe['optim_moment_post'] = self.engine_optim_moment_digest(model)

    def engine_grad_norm(self, model):
        engine = _resolve_engine(model)
        norm = engine.get_global_grad_norm()
        # The metric path mixes this norm with tensors gathered from other ranks' devices; hand back
        # a plain number or the cross-device tensor op raises.
        if norm is None:
            return None
        return float(norm) if hasattr(norm, 'item') else norm

    def unwrap_model(self, model):
        return self.accelerator.unwrap_model(model, keep_torch_compile=False)

    def offload_to_cpu(self, model, optimizer=None, *, offload_model: bool = True) -> None:
        """Move this rank's ZeRO parameters and/or Adam state to CPU for colocation.

        A live ZeRO optimizer is asked to ``offload_states`` for the pieces still on GPU; stage 3
        can only move optimizer state that way for FusedAdam, so other Adam is rebound onto CPU
        buffers by hand. A JSON offload config already on CPU is left there. Passing neither piece
        still releases the caching allocator.
        """
        import torch

        from twinkle.model.offload import offload_record, record_offload, release_caching_allocator
        from twinkle.utils import get_logger

        # Bookkeeping accumulates until reload_to_gpu clears it. A colocation hand-off can offload the
        # optimizer before the transfer and the parameters after it; the second call moves nothing new
        # for the first piece and must not forget what the first call moved.
        moved_model, moved_optim = offload_record(self)
        if not offload_model and optimizer is None:
            release_caching_allocator()
            return

        module = self.unwrap_model(model)
        if getattr(self, '_offload_device', None) is None:
            # The training device, not wherever the parameters happen to sit: the first offload can
            # arrive after the engine already left them on CPU, and that reading would strand them there.
            self._offload_device = self.accelerator.device
        zero = _resolve_zero(model, optimizer)
        include = set()
        manual = False

        if zero is not None:
            include, manual = _select_offload(
                zero, offload_model=offload_model, offload_optimizer=optimizer is not None)
            if include:
                with _offload_param_view(module, _lp_buffer_params(zero, module)):
                    zero.offload_states(include=include, pin_memory=True, non_blocking=False)
                self._ds_used_offload_states = True
                names = {getattr(kind, 'value', str(kind)) for kind in include}
                moved_model = moved_model or 'lp_params' in names
                moved_optim = moved_optim or bool(names.intersection({'hp_params', 'optim_states'}))
            if manual:
                flats = getattr(zero, 'fp32_partitioned_groups_flat', ())
                saved = _offload_flats(flats)
                if saved is not None:
                    self._ds_manual_flats = saved
                self._ds_manual_optim = (
                    _offload_optimizer_tensors(_state_owner(zero, optimizer))
                    or getattr(self, '_ds_manual_optim', False))
                moved_optim = moved_optim or self._ds_manual_flats is not None or self._ds_manual_optim
            if not include and not manual:
                if offload_model:
                    self._ds_manual_params = _offload_parameters(module) or getattr(self, '_ds_manual_params', False)
                    moved_model = moved_model or self._ds_manual_params
                if optimizer is not None:
                    self._ds_manual_optim = (
                        _offload_optimizer_tensors(_state_owner(zero, optimizer))
                        or getattr(self, '_ds_manual_optim', False))
                    moved_optim = moved_optim or self._ds_manual_optim
            # Frozen base weights sit outside the flat lp buffer, so offload_states leaves them resident.
            if offload_model and not getattr(self, '_ds_manual_params', False) and _lp_buffer_params(
                    zero, module) is not None:
                self._ds_manual_params = _offload_parameters(module)
                moved_model = moved_model or self._ds_manual_params
        else:
            if offload_model:
                self._ds_manual_params = _offload_parameters(module) or getattr(self, '_ds_manual_params', False)
                moved_model = moved_model or self._ds_manual_params
            if optimizer is not None:
                self._ds_manual_optim = _offload_optimizer_tensors(optimizer) or getattr(
                    self, '_ds_manual_optim', False)
                moved_optim = moved_optim or self._ds_manual_optim

        record_offload(self, model=moved_model, optimizer=moved_optim)
        names = sorted(getattr(kind, 'value', str(kind)) for kind in include)
        get_logger().info('DeepSpeed colocate offload model=%s optimizer=%s via=%s manual_optim=%s', moved_model,
                          moved_optim, names or 'parameter-storage', manual)
        Torch.empty_cache()

    def reload_to_gpu(self, model, optimizer=None) -> None:
        """Bring back the pieces :meth:`offload_to_cpu` moved. A no-op when nothing moved."""
        import torch

        from twinkle.model.offload import clear_offload_record, offload_record

        moved_model, moved_optim = offload_record(self)
        if not moved_model and not moved_optim:
            return
        device = getattr(self, '_offload_device', None)
        module = self.unwrap_model(model)
        zero = _resolve_zero(model, optimizer)
        if getattr(self, '_ds_used_offload_states', False) and zero is not None:
            zero.reload_states(non_blocking=False)
        self._ds_used_offload_states = False
        saved = getattr(self, '_ds_manual_flats', None)
        if saved and zero is not None:
            _reload_flats(getattr(zero, 'fp32_partitioned_groups_flat', ()), saved, device)
        self._ds_manual_flats = None
        if getattr(self, '_ds_manual_optim', False):
            _reload_optimizer_tensors(_state_owner(zero, optimizer), device)
        self._ds_manual_optim = False
        if getattr(self, '_ds_manual_params', False):
            _reload_parameters(module, device)
        self._ds_manual_params = False
        clear_offload_record(self)
        Torch.synchronize()

    def load_peft_weights(
        self,
        model,
        adapter_weights: Mapping[str, Any],
        adapter_name: str,
    ) -> None:
        from peft.utils import set_peft_model_state_dict

        set_peft_model_state_dict(model, adapter_weights, adapter_name=adapter_name)

    def needs_wrapped_optimizer_state(self) -> bool:
        return True

    def save_optimizer_checkpoint(
        self,
        model,
        optimizer,
        output_path: str,
        *,
        param_name_mapping=None,
        param_state_transform=None,
    ) -> None:
        """Save optimizer state via DeepSpeed engine checkpoint.

        ``output_path`` is a file path; DeepSpeed ``save_checkpoint`` takes a directory, so the
        parent dir is used. Model state is saved too (standard DeepSpeed format).
        """
        # Engine checkpoints round-trip optimizer state under DeepSpeed's internal
        # parameter names, so a caller-side renaming map has no meaning here.
        if param_name_mapping or param_state_transform is not None:
            raise ValueError('DeepSpeed engine checkpoints do not support param_name_mapping or param_state_transform.')
        engine = _resolve_engine(model)
        save_dir = os.path.dirname(output_path)
        # A frozen base never changes and is rebuilt from the HF model at resume, so storing it next
        # to the adapter is pure redundancy (a LoRA zero2 checkpoint carried 132.2 GiB of fp32 base).
        exclude_frozen = self._has_frozen_parameters(engine)
        handle = self._exclude_frozen_subtrees(engine) if exclude_frozen else None
        try:
            engine.save_checkpoint(save_dir, exclude_frozen_parameters=exclude_frozen)
        finally:
            if handle is not None:
                handle.remove()

    @staticmethod
    def _exclude_frozen_subtrees(engine):
        """Keep only what a resume cannot rebuild from the HF model; DeepSpeed's filter walks parameters.

        An adapter run keeps its trainable tensors; anything else drops wholly frozen subtrees, which
        also covers tied aliases and a quantized base's non-parameter quant_state.
        """
        module = engine.module
        trainable = {name for name, p in module.named_parameters(remove_duplicate=False) if p.requires_grad}
        trainable_ancestors = set()
        for name in trainable:
            parts = name.split('.')
            for i in range(1, len(parts)):
                trainable_ancestors.add('.'.join(parts[:i]))
        frozen = {name for name, _ in module.named_modules() if name and name not in trainable_ancestors}
        # An adapter's module state IS its trainable tensors. A quantized layer also emits the frozen
        # weights under an alias naming no module (gptqmodel quant_linear_module.*), so keep, not drop.
        from peft import PeftModel
        adapter_only = isinstance(module, PeftModel)

        def drop(mod, state_dict, prefix, local_metadata):
            for key in list(state_dict):
                if adapter_only:
                    if key not in trainable:
                        del state_dict[key]
                    continue
                parts = key[len(prefix):].split('.')
                for i in range(1, len(parts)):
                    if '.'.join(parts[:i]) in frozen:
                        del state_dict[key]
                        break

        return module.register_state_dict_post_hook(drop)

    @staticmethod
    def _has_frozen_parameters(engine) -> bool:
        """Whether any parameter is frozen; with none, the checkpoint must keep the full state."""
        return any(not param.requires_grad for param in engine.module.parameters())

    @staticmethod
    def _restore_trainable_module_state(src, dst) -> None:
        """Restore a checkpoint that omits frozen parameters: strict on trainable, frozen may be absent.

        torch's own load_result supplies missing/unexpected, so no validation is duplicated here; a
        missing trainable key or any unexpected key is real state loss and raises.
        """
        result = dst.load_state_dict(src, strict=False)
        trainable = {name for name, param in dst.named_parameters() if param.requires_grad}
        missing_trainable = sorted(set(result.missing_keys) & trainable)
        if result.unexpected_keys or missing_trainable:
            raise RuntimeError('DeepSpeed checkpoint module state did not restore the trainable model: '
                               f'missing_trainable={missing_trainable}, '
                               f'unexpected={sorted(result.unexpected_keys)}')

    def _probe_fp32_master(self, engine, load_dir: str) -> None:
        """Compare the live fp32 master weights against the ones in the checkpoint.

        Gated by ``TWINKLE_OPT_MASTER_PROBE`` (a path prefix). With ZeRO offload the trained
        precision lives in a flat fp32 partition held by the CPU optimizer; restoring moments
        without it leaves a master rebuilt from bf16 weights that drifts one step later.
        Every element is compared in chunks via mmap, without materialising the artifact.
        """
        prefix = os.environ.get('TWINKLE_OPT_MASTER_PROBE')
        if not prefix:
            return
        import glob
        import json
        import torch

        rank = int(os.environ.get('RANK') or os.environ.get('LOCAL_RANK') or 0)
        optimizer = getattr(engine, 'optimizer', None)
        live = None
        live_attr = None
        for attr in ('single_partition_of_fp32_groups', 'fp32_partitioned_groups_flat', 'fp32_flat_groups'):
            candidate = getattr(optimizer, attr, None)
            if candidate:
                live, live_attr = candidate, attr
                break
        paths = (
            sorted(glob.glob(os.path.join(load_dir, 'global_step*', f'*rank_{rank}_*optim_states.pt')))
            or sorted(glob.glob(os.path.join(load_dir, f'*rank_{rank}_*optim_states.pt'))))
        # A resume leg's output dir need not exist yet when the probe first runs.
        probe_path = f'{prefix}.rank{rank}.jsonl'
        os.makedirs(os.path.dirname(probe_path) or '.', exist_ok=True)
        record = {
            'rank': rank,
            'live_attr': live_attr,
            'live_groups': len(live) if live is not None else 0,
            'artifact': os.path.basename(paths[0]) if paths else None,
        }
        if live is None or not paths:
            record['error'] = 'no live master or no optim-states artifact found'
            with open(probe_path, 'a') as handle:
                handle.write(json.dumps(record) + '\n')
            return
        try:
            saved_obj = torch.load(paths[0], map_location='cpu', mmap=True, weights_only=True)
        except Exception:
            # The optim-states artifact can carry non-tensor members weights-only loading refuses;
            # this file was written by this process's own save, so it is not untrusted input.
            saved_obj = torch.load(paths[0], map_location='cpu', mmap=True, weights_only=False)
        saved_osd = saved_obj.get('optimizer_state_dict', saved_obj)
        saved = None
        for key in ('single_partition_of_fp32_groups', 'fp32_flat_groups'):
            if saved_osd.get(key):
                saved = saved_osd[key]
                record['saved_key'] = key
                break
        detail = []
        base = getattr(optimizer, 'optimizer', None)
        live_state = getattr(base, 'state', None) or {}
        # ZeRO-2 offload nests moments under ``base_optimizer_state``, ZeRO-3 under
        # ``optimizer_state_dict``; both hold a torch-style state/param_groups dict.
        saved_container = None
        saved_container_key = None
        for key in ('base_optimizer_state', 'optimizer_state_dict'):
            if isinstance(saved_osd.get(key), dict):
                saved_container, saved_container_key = saved_osd[key], key
                break
        saved_state = saved_container.get('state') if saved_container is not None else None
        record['saved_moment_container'] = saved_container_key
        record['saved_moment_groups'] = len(saved_state) if isinstance(saved_state, dict) else None
        for index, live_group in enumerate(live):
            if live_group is None or saved is None or index >= len(saved) or saved[index] is None:
                detail.append({'group': index, 'skipped': True})
                continue
            saved_group = saved[index]
            entry = {'group': index}
            entry.update(self._compare_flat(live_group, saved_group, check_bf16=True))
            entry.update(self._compare_moments(live_state, live_group, saved_state, index))
            detail.append(entry)
        record['detail'] = detail
        with open(probe_path, 'a') as handle:
            handle.write(json.dumps(record) + '\n')

    @staticmethod
    def _compare_flat(live_tensor, saved_tensor, *, chunk: int = 1 << 24, check_bf16: bool = False) -> dict:
        """Compare two flat partitions element by element, in full, one chunk at a time.

        Chunking covers every element while keeping peak memory at a chunk: the saved side is
        mmap-backed and the live side is never copied whole.
        """
        import torch

        live = live_tensor.detach().flatten()
        saved = saved_tensor.detach().flatten()
        total = min(live.numel(), saved.numel())
        differing = 0
        worst = 0.0
        bf16_of_saved = True
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            live_values = live[start:stop].to(device='cpu', dtype=torch.float32)
            saved_values = saved[start:stop].to(torch.float32)
            differing += int((live_values != saved_values).sum())
            if differing:
                worst = max(worst, float((live_values - saved_values).abs().max()))
            if check_bf16 and bf16_of_saved:
                bf16_of_saved = bool((live_values == saved_values.to(torch.bfloat16).to(torch.float32)).all())
        out = {
            'numel': int(live_tensor.numel()),
            'compared': int(total),
            'differing': differing,
            'exact': differing == 0,
            'worst_abs_diff': worst,
        }
        if check_bf16:
            # True means the master holds bf16-rounded values (never restored, or restored through
            # a narrowing copy); either way the fp32 precision is gone.
            out['live_is_bf16_of_saved'] = bf16_of_saved
        return out

    @staticmethod
    def _compare_moments(live_state, live_group, saved_state, index) -> dict:
        """Compare the restored Adam moments against the checkpoint's, over their whole partition.

        Wrong moments still reproduce the first resumed step exactly (it depends only on the
        weights). ZeRO-2 offload stores them under ``base_optimizer_state`` keyed by group then
        position; the live ones hang off the inner CPU optimizer, keyed by the fp32 partition tensor.
        """
        import torch

        out = {}
        live_entry = None
        try:
            live_entry = live_state.get(live_group) if hasattr(live_state, 'get') else None
        except TypeError:
            live_entry = None
        saved_entry = saved_state.get(index) if isinstance(saved_state, dict) else None
        for key in ('exp_avg', 'exp_avg_sq'):
            live_tensor = live_entry.get(key) if isinstance(live_entry, dict) else None
            saved_tensor = saved_entry.get(key) if isinstance(saved_entry, dict) else None
            if not torch.is_tensor(live_tensor) or not torch.is_tensor(saved_tensor):
                out[key] = {
                    'present': (torch.is_tensor(live_tensor), torch.is_tensor(saved_tensor)),
                }
                continue
            out[key] = DeepSpeedStrategy._compare_flat(live_tensor, saved_tensor)
        live_step = live_entry.get('step') if isinstance(live_entry, dict) else None
        saved_step = saved_entry.get('step') if isinstance(saved_entry, dict) else None
        out['step'] = {
            'live': int(live_step.item()) if torch.is_tensor(live_step) else live_step,
            'saved': int(saved_step.item()) if torch.is_tensor(saved_step) else saved_step,
        }
        return out

    @staticmethod
    def _has_optimizer_state(load_dir: str) -> bool:
        """Whether the checkpoint carries a DeepSpeed optimizer-state artifact for this rank.

        Distinguishes "no optimizer state to restore" (module-only resume, different world size)
        from "it has one and loading failed"; only the first is a legitimate reason to keep going.
        """
        import glob

        rank = int(os.environ.get('RANK') or os.environ.get('LOCAL_RANK') or 0)
        return any(
            glob.glob(pattern) for pattern in (
                os.path.join(load_dir, 'global_step*', f'*rank_{rank}_*optim_states.pt'),
                os.path.join(load_dir, f'*rank_{rank}_*optim_states.pt'),
            ))

    def load_optimizer_checkpoint(
        self,
        model,
        optimizer,
        input_path: str,
        *,
        param_name_mapping=None,
        param_state_transform=None,
    ) -> None:
        """Load optimizer state from a DeepSpeed engine checkpoint."""
        from twinkle.utils import get_logger

        logger = get_logger()
        if param_name_mapping or param_state_transform is not None:
            raise ValueError('DeepSpeed engine checkpoints do not support param_name_mapping or param_state_transform.')
        engine = _resolve_engine(model)
        load_dir = os.path.dirname(input_path)
        try:
            engine.load_checkpoint(load_dir, custom_load_fn=self._restore_trainable_module_state)
        except (KeyError, FileNotFoundError, RuntimeError) as e:
            # A resume whose optimizer state did not load looks healthy for one step and then drifts;
            # do not swallow the failure into a warning.
            if self._has_optimizer_state(load_dir):
                raise RuntimeError(
                    f'Failed to load the DeepSpeed optimizer state from {load_dir}: {e}. Training on an '
                    'unrestored optimizer diverges from the source run one step after the resume.') from e
            logger.warning(f'{load_dir} carries no optimizer state for this rank; resumed the model only: {e}')
        self._probe_fp32_master(engine, load_dir)

    def get_full_state_dict(self, model) -> dict:
        """Collect full state dict (with persistent buffers), gathering ZeRO-3 partitioned params."""
        unwrapped = self.unwrap_model(model)
        state = collect_local_state(unwrapped, include_buffers=True)
        with self.params_for_read(model, list(state.values())):
            return {name: tensor.cpu() for name, tensor in state.items()}

    def load_full_state_dict(self, model, state_dict) -> None:
        """Load a full state dict into the (possibly partitioned) model."""
        unwrapped = self.unwrap_model(model)
        if self.is_zero_stage(3):
            from deepspeed.runtime.zero import GatheredParameters

            params = list(unwrapped.parameters())
            with GatheredParameters(params):
                unwrapped.load_state_dict(state_dict, strict=False)
        else:
            unwrapped.load_state_dict(state_dict, strict=False)

    @contextmanager
    def params_for_read(self, model, params):
        """Hold the ZeRO-3 parameters among ``params`` fully readable for the block, then re-partition them.

        A no-op below stage 3 and for parameters ZeRO-3 does not own. Gather on entry, release on
        exit. Writes to the gathered buffers do not reach the optimizer's shard:
        ``Init._partition_param`` with ``has_been_updated=False`` frees ``param.data`` without
        copying it back into ``ds_tensor``, so a merge/unmerge round trip is safe for training.
        """
        zero_params = [p for p in params if hasattr(p, 'ds_id')]
        if not (self.is_zero_stage(3) and zero_params):
            yield
            return
        self._gather_for_read(model, zero_params)
        try:
            yield
        finally:
            self._release_after_read(model, zero_params)

    def read_chunk_bytes(self) -> Optional[int]:
        # A read scope allocates the gathered form of every parameter it is handed before the first
        # collective, so one scope over the whole model peaks at a full model copy.
        return _READ_CHUNK_BYTES if self.is_zero_stage(3) else None

    def _gather_for_read(self, model, zero_params) -> None:
        """Drain in-flight gathers, then bring ``zero_params`` to the full gathered state.

        ``GatheredParameters.__exit__`` partitions everything it gathered, which raises on
        persist-flagged parameters still referenced by submodules and on in-flight async gathers.
        Drain via the parameter offloader's ``partition_all_parameters`` (waits every handle,
        clears active-module references), then a plain synchronous ``all_gather`` re-gathers.
        """
        try:
            engine = _resolve_engine(model)
        except ValueError:
            # The initial weight sync runs before the lazy engine exists: parameters are already
            # sharded but there is no offloader or in-flight gather, so gather directly.
            zero_params[0].all_gather(param_list=zero_params)
            return
        parameter_offload = getattr(getattr(engine, 'optimizer', None), 'parameter_offload', None)
        if parameter_offload is not None:
            parameter_offload.partition_all_parameters()
        zero_params[0].all_gather(param_list=zero_params)

    def _release_after_read(self, model, zero_params) -> None:
        """Put ``zero_params`` back to the partitioned state :meth:`_gather_for_read` found them in.

        The coordinator drives the next forward from a recorded fetch trace; an already-AVAILABLE
        parameter is skipped by the fetch yet still pops the prefetch queue, raising a tracing
        error. Re-partitioning restores the state the gather found.
        """
        try:
            engine = _resolve_engine(model)
        except ValueError:
            # Before the lazy engine exists there is no coordinator or in-flight handles: partition
            # directly, or the engine's first fetch trace records already-gathered parameters.
            for param in zero_params:
                param.partition()
            return
        parameter_offload = getattr(getattr(engine, 'optimizer', None), 'parameter_offload', None)
        if parameter_offload is None:
            for param in zero_params:
                param.partition()
            return
        parameter_offload.partition_all_parameters()

    def get_adapter_state_dict(self, model, adapter_name: str) -> dict:
        """Collect LoRA parameters, trained modules_to_save copies and their buffers, gathering under ZeRO-3."""
        unwrapped = self.unwrap_model(model)
        state = collect_local_state(unwrapped, include_buffers=True)
        selected = {n: t for n, t in state.items() if key_belongs_to_adapter(n, adapter_name)}
        # ZeRO-3 partitions parameters only; buffers are plain tensors and pass through it.
        with self.params_for_read(model, list(selected.values())):
            return {n: t.cpu() for n, t in selected.items()}

    # -- DeepSpeed-specific -------------------------------------------------

    def gather_parameters(self, params):
        """Context manager to gather ZeRO-3 partitioned parameters.

        Usage::

            with strategy.gather_parameters(list(model.parameters())):
                # params are fully gathered here
                ...
        """
        if self.is_zero_stage(3):
            from deepspeed.runtime.zero import GatheredParameters

            return GatheredParameters(params)
        return nullcontext()

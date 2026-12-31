# Copyright (c) ModelScope Contributors. All rights reserved.
"""Contract and shared defaults of the transformers-side training strategies.

``MegatronStrategy`` does NOT inherit this base; the two families share only the smaller
surface ``MegatronModel`` calls (wrap/unwrap, offload/reload, reduce_loss, mcore hooks).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Mapping, Optional

from twinkle.utils import get_logger

logger = get_logger()

# Env flags transformers/accelerate read to pick their FSDP-aware loading path (rank0 load,
# meta-device placement, no full CPU materialization per rank).
_FSDP_EFFICIENT_LOADING_ENV = {
    'ACCELERATE_USE_FSDP': 'true',
    'FSDP_CPU_RAM_EFFICIENT_LOADING': 'true',
}


def resolve_frozen_towers(model, paths) -> list[tuple[str, Any]]:
    """``(path, module)`` for every tower ``path`` the model actually has.

    ``paths`` are the ``fsdp_config['ignored_modules']`` entries. A model family declares them
    against the base model, while a PEFT wrapper prefixes ``base_model.model.`` and would
    mis-traverse ``model`` (gemma4_unified LoRA), so resolve against the base model; its tower
    parameters are the same objects FSDP must ignore. A family-declared tower can be absent on a
    specific checkpoint (gemma-4-31B leaves audio_tower=None): such paths are skipped.
    """
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    towers = []
    for path in paths or ():
        try:
            towers.append((path, base.get_submodule(path)))
        except AttributeError:
            continue
    return towers


def settle_frozen_tower(tower, *, device, param_dtype) -> None:
    """Place an FSDP-ignored (unsharded) tower and align it with the compute dtype.

    FSDP2 neither shards nor device-places ``ignored_params``, and they escape its mixed-precision
    cast, while ``cast_forward_inputs`` still hands the tower bf16 activations. ``param_dtype``
    is the ``MixedPrecisionPolicy.param_dtype`` the sharded modules run with (``None`` leaves the
    tower weights as loaded).
    """
    import torch

    tower.to(device=device)
    if param_dtype is None:
        return
    # Parameters only: a Module.to(dtype) would also round float buffers such as the rotary
    # inv_freq to bf16, and the large rotation angles lose all precision there.
    for param in tower.parameters():
        param.data = param.data.to(param_dtype)
    # The tower escapes cast_forward_inputs on its own inputs too: an upstream tower may hand it fp32
    # activations, so cast floating inputs to the compute dtype to keep weight and input aligned.

    def _cast_tower_inputs(module, args, kwargs, _dt=param_dtype):
        args = tuple(a.to(_dt) if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args)
        kwargs = {
            k: v.to(_dt) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            for k, v in kwargs.items()
        }
        return args, kwargs

    tower.register_forward_pre_hook(_cast_tower_inputs, with_kwargs=True)

    # The tower escapes FSDP's output cast too: under bf16 autocast its LayerNorm runs in fp32 and the fp32
    # residual reaches the output, so cast a floating tensor output back to the compute dtype.

    def _cast_tower_output(module, args, output, _dt=param_dtype):
        if isinstance(output, torch.Tensor) and output.is_floating_point():
            return output.to(_dt)
        return output

    tower.register_forward_hook(_cast_tower_output)


def enable_moe_unused_param_sync(model) -> None:
    """Let FSDP2 reduce-scatter zero gradients for the parameters MoE routing left unused.

    Conditional routing uses different trainable parameters (e.g. expert LoRA) on each data
    parallel rank; without the zero gradients the ranks' reduce-scatter collectives mismatch.
    """
    from torch.distributed.fsdp import FSDPModule

    if not isinstance(model, FSDPModule) or not hasattr(model, 'set_reduce_scatter_unused_params'):
        return
    from ..moe.expert_parallel import find_moe_blocks_with_names
    if find_moe_blocks_with_names(model):
        model.set_reduce_scatter_unused_params(True)


@contextmanager
def lora_merge_placements(model):
    """Make peft's in-place ``base += B @ A`` placement-legal under FSDP2, then restore.

    DTensor rejects an in-place add unless the delta carries the base's own placement, so
    replicating both factors is not enough (it yields a Replicate delta onto a Shard(0) base).
    A is replicated to keep the contracted rank dim whole and B takes the base's dim-0
    sharding, which makes the product come out sharded exactly like the base. A base dim
    shorter than the mesh cannot shard at all, so that module's base is replicated instead;
    its merged value is redistributed back onto the original placement on exit, since the
    in-place add lands on the replicated copy.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard
    saved = []

    def _place(layer, placements, keep_result):
        weight = layer.weight
        if isinstance(weight, DTensor) and list(weight.placements) != list(placements):
            saved.append((layer, weight, keep_result))
            # FSDP2 stores the DTensor AS the parameter: assigning .data would leave the
            # outer DTensor's placements untouched, so replace the parameter itself.
            layer._parameters['weight'] = weight.redistribute(placements=placements)

    for module in model.modules():
        base_layer = getattr(module, 'base_layer', None)
        base_weight = getattr(base_layer, 'weight', None)
        if not isinstance(base_weight, DTensor) or base_weight.ndim != 2:
            continue
        if not all(isinstance(p, Replicate) or (isinstance(p, Shard) and p.dim == 0) for p in base_weight.placements):
            continue
        mesh = base_weight.device_mesh
        # A dim shorter than the mesh cannot carry a real shard: the product collapses to Replicate, so the
        # base must follow. The mesh axis is the placement's position, not the tensor dim it shards.
        degenerate = any(
            isinstance(p, Shard) and base_weight.shape[p.dim] < mesh.size(i)
            for i, p in enumerate(base_weight.placements))
        if degenerate:
            _place(base_layer, [Replicate()] * mesh.ndim, keep_result=True)
            factor_placements = [Replicate()] * mesh.ndim
        else:
            factor_placements = list(base_weight.placements)
        for attr, placements in (('lora_A', [Replicate()] * mesh.ndim), ('lora_B', factor_placements)):
            bank = getattr(module, attr, None)
            if bank is None:
                continue
            for layer in bank.values():
                _place(layer, placements, keep_result=False)
    try:
        yield
    finally:
        for layer, weight, keep_result in reversed(saved):
            if keep_result:
                layer._parameters['weight'] = layer._parameters['weight'].redistribute(
                    placements=list(weight.placements))
            else:
                layer._parameters['weight'] = weight


@contextmanager
def fsdp_pretrained_load_context(enabled: bool):
    """Enable the env flags required for transformers FSDP-aware loading when needed.

    Load-scoped: the flags are restored (or popped) even when loading raises.
    """
    if not enabled:
        yield
        return

    saved_env = {key: os.environ.get(key) for key in _FSDP_EFFICIENT_LOADING_ENV}
    os.environ.update(_FSDP_EFFICIENT_LOADING_ENV)
    try:
        yield
    finally:
        for key, old_val in saved_env.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


class TransformerStrategyBase(ABC):
    """Required face + shared defaults for accelerate/deepspeed/native_fsdp strategies."""

    # The expert-parallel mesh (``ep`` x ``ep_fsdp``) of a strategy that runs EP; None elsewhere.
    ep_fsdp_device_mesh = None

    # ── layer 1: required, engine-specific ─────────────────────────────────

    @abstractmethod
    def wrap_model(self, model, *args):
        """Attach the parallelism machinery (FSDP/ZeRO/...), returning the wrapped model."""
        ...

    @abstractmethod
    def unwrap_model(self, model):
        """Peel the parallelism wrappers off, returning the underlying module."""
        ...

    @abstractmethod
    def get_full_state_dict(self, model) -> dict[str, Any]:
        """Collect the full state dict (parameters and persistent buffers)."""
        ...

    @abstractmethod
    def load_full_state_dict(self, model, state_dict) -> None:
        """Load a full (non-sharded) state dict into the model in-place."""
        ...

    def _probe_load_precision(self, model, state_dict, *, after):
        """Report whether a full-state-dict load preserves the checkpoint's precision.

        Gated by ``TWINKLE_LOAD_PRECISION_PROBE`` (a path prefix). The fraction of loaded elements
        that are bf16-representable reads out a downcast (near zero = full precision survived);
        the destination dtype is reported alongside to distinguish a load-time downcast followed
        by promotion from genuinely bf16 weights.
        """
        prefix = os.environ.get('TWINKLE_LOAD_PRECISION_PROBE')
        if not prefix:
            return
        import json
        # torch is not a module-level dependency of this base; do not re-import os here -- a
        # function-local binding would shadow the module binding the guard above used.
        import torch

        # Sample the parameters the load actually writes: an adapter checkpoint carries only LoRA
        # keys, so sampling named_parameters() order would measure the frozen bf16 base instead.
        targets = set(state_dict.keys())
        candidates = [(name, param) for name, param in model.named_parameters() if name in targets]
        if not candidates:
            candidates = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        if not candidates:
            candidates = list(model.named_parameters())
        limit = int(os.environ.get('TWINKLE_LOAD_PRECISION_PROBE_PARAMS', 8))
        # Spread the sample evenly over the candidate list, both ends included: a head-only or
        # fixed-stride sample can miss a truncated write at the tail.
        count = len(candidates)
        if count <= max(limit, 1):
            order = list(range(count))
        elif limit <= 1:
            order = [0]
        else:
            order = [round(i * (count - 1) / (limit - 1)) for i in range(limit)]
        sampled = 0
        representable = 0
        total = 0
        sampled_names = []
        for index in order:
            if sampled >= limit:
                break
            name, param = candidates[index]
            local = param.to_local() if hasattr(param, 'to_local') else param
            if local.numel() == 0 or not local.is_floating_point():
                continue
            sampled += 1
            sampled_names.append(name)
            flat = local.detach().float().flatten()
            total += flat.numel()
            representable += int((flat.to(torch.bfloat16).to(torch.float32) == flat).sum().item())
        record = {
            'rank': int(os.environ.get('RANK') or os.environ.get('LOCAL_RANK') or 0),
            'phase': 'after' if after else 'before',
            # The destination dtypes that matter are those of the parameters being written; over the
            # whole model they mix the frozen base in and hide which side the load landed on.
            'dest_dtypes': sorted({str(p.dtype)
                                   for _, p in candidates}),
            'src_dtypes': sorted({str(v.dtype)
                                  for v in state_dict.values() if torch.is_tensor(v)}),
            'targeted': len(candidates),
            'params_sampled': sampled,
            # Report the names and stride the ratio was taken over, so two runs' ratios are
            # comparable and the subset reproducible.
            'sampled_params': sampled_names,
            'elements': total,
            'bf16_representable_ratio': (representable / total) if total else None,
        }
        with open(f'{prefix}.rank{record["rank"]}.jsonl', 'a') as handle:
            handle.write(json.dumps(record) + '\n')

    @abstractmethod
    def get_adapter_state_dict(self, model, adapter_name: str) -> dict[str, Any]:
        """Collect LoRA parameters, trained modules_to_save copies and their buffers."""
        ...

    @abstractmethod
    def save_optimizer_checkpoint(self,
                                  model,
                                  optimizer,
                                  output_path: str,
                                  *,
                                  param_name_mapping: dict[str, str] | None = None,
                                  param_state_transform: Callable[[str, Any], Any] | None = None) -> None:
        """Persist optimizer state under ``output_path``.

        ``param_state_transform(name, tensor)`` receives every per-parameter state entry at
        checkpoint time and returns the tensor to store, for parameters whose live shape
        differs from their checkpoint shape."""
        ...

    @abstractmethod
    def load_optimizer_checkpoint(self,
                                  model,
                                  optimizer,
                                  input_path: str,
                                  *,
                                  param_name_mapping: dict[str, str] | None = None,
                                  param_state_transform: Callable[[str, Any], Any] | None = None) -> None:
        """Restore optimizer state from ``input_path`` (same ``param_state_transform`` contract, applied
        to the checkpoint entries before they reach the optimizer)."""
        ...

    # ── layer 2: required, with a universal default ────────────────────────

    def init_kwargs(self) -> dict[str, Any]:
        """Extra kwargs the model construction call needs for this strategy.

        Strategies without engine-specific load kwargs return an empty dict.
        """
        return {}

    def capture_pre_ep_state_if_needed(self, model, *, enable_ep: bool) -> None:
        """Snapshot pre-expert-parallel weights; only needed where EP rewrites modules."""
        return

    def use_rank0_pretrained_broadcast(self) -> bool:
        """Whether only the loading-source ranks read pretrained weights, the rest building on meta
        until ``wrap_model`` broadcasts the shards."""
        return False

    def is_pretrained_loading_source(self) -> bool:
        """Whether this rank reads pretrained weights from disk."""
        return True

    def adjust_gradient_checkpointing_kwargs(self, kwargs: dict[str, Any] | None) -> dict[str, Any] | None:
        """The ``gradient_checkpointing_kwargs`` this strategy's wrapper can run with."""
        return kwargs

    def fill_auto(self, micro_batch_size: int, gradient_accumulation_steps: int) -> None:
        """Receive the call's batch geometry before the first wrap, for configs that size themselves by it."""
        return

    def adjust_optimizer_kwargs(self, optimizer_cls, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The optimizer constructor kwargs this strategy's parameter layout can step with."""
        return kwargs

    def get_ep_clip_kwargs(self, model) -> dict[str, Any]:
        """Extra kwargs for ``normalize_and_clip_grad_norm`` when expert parameters live on their own mesh."""
        return {}

    def load_peft_weights(self, model, adapter_weights: Mapping[str, Any], adapter_name: str) -> None:
        """Load adapter weights into the (possibly wrapped) model in-place."""
        from peft.utils import set_peft_model_state_dict

        set_peft_model_state_dict(model, adapter_weights, adapter_name=adapter_name)

    def needs_wrapped_optimizer_state(self) -> bool:
        """Whether optimizer state can only be saved or restored once the model is wrapped."""
        return False

    def uses_dtensor_sharding(self) -> bool:
        """Whether sharded parameters are FSDP2 DTensors (a single rank holds plain tensors).

        False for engines that partition parameters their own way, whose ``state_dict()`` does
        not expose the trained values without an engine-specific gather.
        """
        return False

    def keeps_adapter_merged_while_lent(self) -> bool:
        """Whether a LoRA merge can stay folded into the weights while the devices are lent out.

        A strategy that only materializes full parameters inside a read scope cannot hold the
        merge across the lending window.
        """
        return False

    def prepare_adapter_config(self, config_or_dir, model):
        """Guard a PEFT LoRA config against what ``ParamWrapper`` cannot do, judging its FINAL shape.

        peft fills ``target_parameters`` only inside ``get_peft_model`` (after this hook), so ask
        peft's own in-place converter what the config will become, on a copy. DoRa and ``lora_bias``
        are refused; ``lora_dropout`` cannot apply to a parameter and is dropped with a warning.

        This hook rewrites ``target_modules`` too: on peft < 0.22 it replaces the ``all-linear``
        sentinel with an explicit name list. Whatever narrows that sentinel must therefore run
        before this hook, not after.
        """
        from copy import deepcopy
        from peft import LoraConfig
        from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

        if not isinstance(config_or_dir, LoraConfig):
            return config_or_dir
        config = config_or_dir
        try:
            from peft.utils import transformers_weight_conversion as _twc
            from peft.utils.transformers_weight_conversion import (convert_peft_config_for_transformers,
                                                                   get_model_conversion_mapping)
        except ImportError:  # peft without the transformers-v5 weight conversion: nothing to probe
            return config
        # Match the installed peft's injection order: peft >= 0.22 resolves the "all-linear" sentinel
        # inside its MoE converter (keep it intact); peft 0.19 char-splits it (pre-expand to names).
        string_resolving = hasattr(_twc, '_resolve_string_target_modules')
        probe = deepcopy(config)
        if not string_resolving:
            probe = _maybe_include_all_linear_layers(probe, model)
        convert_peft_config_for_transformers(probe, model, get_model_conversion_mapping(model))
        # Pre-expand for peft 0.19, whose get_peft_model converter char-splits the 'all-linear'
        # sentinel; peft >= 0.22 resolves it itself. Every exit needs this: a probe with no
        # target_parameters returns early below, and the raw sentinel would still reach peft.
        if not string_resolving:
            config = _maybe_include_all_linear_layers(config, model)
        target_params = getattr(probe, 'target_parameters', None) or []
        if not target_params:
            return config
        if getattr(config, 'use_dora', False):
            raise ValueError('PEFT ParamWrapper does not support use_dora=True with target_parameters; '
                             'disable DoRA when training expert parameters.')
        if getattr(config, 'lora_bias', False):
            raise ValueError('PEFT ParamWrapper does not support lora_bias=True with target_parameters.')
        if float(getattr(config, 'lora_dropout', 0.0) or 0.0) > 0.0:
            logger.warning(f'lora_dropout={config.lora_dropout} is dropped: peft targets the fused expert parameters '
                           f'{sorted(target_params)} through ParamWrapper, which cannot apply dropout.')
            config.lora_dropout = 0.0
        return config

    def pretrained_load_context(self):
        """Context manager active while ``from_pretrained`` loads weights."""
        return nullcontext()

    def params_for_read(self, model, params):
        """Hold ``params`` fully readable for the reads made inside the block.

        A partitioning strategy gathers on entry and puts them back on exit (also when the block
        raises); the default leaves the parameters as they are.
        """
        return nullcontext()

    def read_chunk_bytes(self) -> int | None:
        """Byte budget of one read scope; None reads a whole publication in a single scope."""
        return None

    def readout_forward(self, model, inputs):
        """Run the wrapped ``model`` on ``inputs`` for a forward whose outputs are only read,
        letting the strategy undo training-only wrapper behavior. The default is the plain call."""
        return model(**inputs, use_cache=False)

    # ── layer 3: optional capabilities ─────────────────────────────────────

    def offload_to_cpu(self, model, optimizer=None, *, offload_model: bool = True) -> None:
        """Weight offload for colocation; strategies without it must refuse loudly.

        ``offload_model=False`` asks to leave parameters resident and move only ``optimizer``
        when one is passed. Strategies that cannot move either piece still refuse.
        """
        raise NotImplementedError(
            f'{type(self).__name__} does not support weight offload, which the colocation '
            'flow requires. Use a strategy with offload support (accelerate / native FSDP / deepspeed / megatron).')

    def reload_to_gpu(self, model, optimizer=None) -> None:
        """Bring back whatever :meth:`offload_to_cpu` moved; a no-op when nothing was moved."""
        from twinkle.model.offload import offload_record
        if not any(offload_record(self)):
            return
        raise NotImplementedError(
            f'{type(self).__name__} does not support weight offload, which the colocation '
            'flow requires. Use a strategy with offload support (accelerate / native FSDP / deepspeed / megatron).')

    def reload_params(self, model, params) -> None:
        """Bring back only ``params`` from an offload; the rest stays offloaded, so is the offload record.

        ZeRO-3 moves the parameter's shard (``ds_tensor``), everyone else its storage. A parameter already
        on the device, and a strategy that never offloaded, need nothing.
        """
        import torch

        device = getattr(self, '_offload_device', None)
        if device is None:
            return
        wanted = {id(param) for param in params}
        for param in self.unwrap_model(model).parameters():
            if id(param) not in wanted:
                continue
            target = getattr(param, 'ds_tensor', None)
            if not torch.is_tensor(target):
                target = param
            if hasattr(target, 'to_local'):
                # A sharded tensor stays where its module placed it; the export stages its copy onto the device.
                continue
            if target.numel() > 0 and target.device.type == 'cpu':
                target.data = target.data.to(device, non_blocking=False)
            grad = getattr(param, 'grad', None)
            if torch.is_tensor(grad) and grad.numel() > 0 and grad.device.type == 'cpu':
                # Rebind storage: assigning a device tensor to a parameter that still sits on the host is rejected.
                grad.data = grad.data.to(device, non_blocking=False)

    def optimizer_checkpoint_exists(self, output_dir: str) -> bool:
        """Whether this strategy's optimizer checkpoint is present in ``output_dir``.

        The artifact's layout belongs to the strategy that wrote it (default: a single
        ``optimizer.pt``; DeepSpeed writes its own directory), so callers must ask rather than
        hardcode a filename.
        """
        import os

        return os.path.exists(os.path.join(output_dir, 'optimizer.pt'))

    def owns_update_step(self) -> bool:
        """Whether this strategy, rather than the training loop, drives the parameter update.

        DeepSpeed's wrapper ``step``/``zero_grad`` are ``pass``: the caller must drive the engine
        (``engine.backward`` then ``engine.step``) or no weight ever updates. Strategies that own
        the update say so here; the loop routes its backward and clipping through the hooks below.
        """
        return False

    def param_lane_status(self) -> str:
        """Reliability of the param pre/post digest lane in step-probe records.

        'authoritative': pre/post directly reflect the update (FSDP2, DDP, non-offload ZeRO-0/1/2).
        'stale_view': offload tier -- bf16 param view not yet updated by copy-back at digest time;
            master lane is authoritative instead.
        'partitioned': ZeRO-3 -- some params read as numel==0 placeholders; master lane is
            authoritative instead.
        """
        return 'authoritative'

    def engine_backward(self, model, loss, *, sync_gradients: bool) -> None:
        """Run the backward for one micro-batch, applying the update at the accumulation boundary."""
        raise NotImplementedError(f'{type(self).__name__} does not own the update step.')

    def engine_grad_norm(self, model):
        """The gradient norm the engine computed while stepping, in place of clipping a second time."""
        raise NotImplementedError(f'{type(self).__name__} does not own the update step.')

    def engine_counters(self, model) -> dict[str, int]:
        """The owning engine's own step counters, or an empty dict when no engine owns the update.

        The engine's counters determine the accumulation boundary; a resume that restores weights
        and optimizer state but not them shifts which micro-batches the first update aggregates.
        """
        return {}

    @staticmethod
    def _chunk_stats(flat, chunks: int = 64, width: int = 4096) -> list:
        """Per-chunk ``[sum, absmax, sum_of_squares]`` over a strided sample of a flat partition.

        ``chunks`` samples of ``width`` elements at even strides keep the digest cheap while able
        to see a difference anywhere in the partition.

        Every reduction must be exact and schedule-independent: ``torch.sum`` reduces in parallel
        and its last digit drifts between runs on identical data. ``math.fsum`` (over ``tolist``,
        lossless into float64) and ``max`` are order-independent, so identical input digests identically.
        """
        import math

        numel = flat.numel()
        if numel == 0:
            return []
        stride = max(numel // chunks, width)
        if stride == width:
            # Every element is reachable, so tile exactly: anchoring a final window at numel - width
            # would double-count the overlap and corrupt the sum/norm a covered=True digest reports.
            starts = list(range(0, numel, width))
        else:
            starts = list(range(0, numel - width + 1, stride)) or [0]
            # The strided walk leaves the partition's tail unsampled; anchor a final window there
            # (the overlap is acceptable in a sample, which covered=False declares non-authoritative).
            if numel >= width and (numel - width) % stride and starts[-1] != numel - width:
                starts.append(numel - width)
        out = []
        for start in starts:
            values = flat[start:start + width].tolist()
            out.append([math.fsum(values), max(abs(v) for v in values), math.fsum(v * v for v in values)])
        return out

    @staticmethod
    def _aggregate(stats: list) -> list:
        """``[sum, absmax, norm]`` combined from per-chunk stats in a fixed order."""
        import math

        if not stats:
            return [0.0, 0.0, 0.0]
        return [
            math.fsum(s[0] for s in stats),
            max(s[1] for s in stats),
            math.sqrt(math.fsum(s[2] for s in stats)),
        ]

    @staticmethod
    def _bits_fingerprint(flat, block: int = 1 << 24) -> list:
        """Two order-independent exact integers that change if any element's bits change.

        Delegates to :func:`twinkle.utils.torch_utils.bits_fingerprint` (exact per-element
        comparison independent of the reduction schedule).
        """
        from twinkle.utils.torch_utils import bits_fingerprint
        return bits_fingerprint(flat, block=block)

    @staticmethod
    def _full_coverage_chunks(numel: int, width: int = 4096, element_budget: int = 1 << 26) -> int:
        """The chunk count that makes a strided sample cover every element of a ``numel``-long partition.

        ``stride = max(numel // chunks, width)``, so coverage is complete once ``chunks >= numel / width``.
        A strided sample can only prove a difference exists, never that one is absent, so full coverage
        is gated to the single step under investigation rather than run every step.

        Bounded by an element budget: the exact per-chunk reduction makes the cost grow with the
        partition. Callers must report coverage from what the chunk count actually buys
        (``_coverage_complete``), never claim ``covered=True`` for a truncated digest.
        """
        needed = max(1, -(-numel // width))
        return min(needed, max(1, element_budget // width))

    @staticmethod
    def _coverage_complete(numel: int, chunks: int, width: int = 4096) -> bool:
        """Whether ``chunks`` strided windows of ``width`` reach every element of a ``numel``-long partition.

        ``_chunk_stats`` uses ``stride = max(numel // chunks, width)``, so the sample is exhaustive
        exactly when ``chunks * width >= numel`` -- reads what was obtained, which the element budget
        in ``_full_coverage_chunks`` can make less than what was requested.
        """
        return chunks * width >= numel

    def engine_master_digest(self, model, *, stepped: bool = False, step: int | None = None) -> dict[str, Any]:
        """Digest of the float32 master this strategy's optimizer actually updates.

        Offload tiers keep the trained precision in a flat CPU partition the model's parameters are
        only a bf16 view of, so digest the partition, spread across its whole length (a prefix sample
        can miss a difference past the first elements).

        ``agg`` sizes and locates a difference; ``bits`` decides identity. ``stepped`` tells an
        engine-owning strategy whether its engine already ran this step's update; ``step`` is the
        caller-supplied number for a strategy whose update happens in the loop.
        """
        return {}

    def engine_optim_moment_digest(self, model, optimizer=None, *, step: int | None = None) -> dict[str, Any]:
        """Digest of the Adam moments the next update will read, or an empty dict.

        Where the moments live depends on who owns the update: an engine-owning strategy reads them
        from its inner optimizer (keyed by the engine's partition tensor) itself; a loop-owning
        strategy's moments sit in the loop's optimizer, which the caller passes in. ``step`` is the
        step the caller is digesting, for a strategy with no engine counter to read.
        """
        return {}

    def engine_grad_partition_digest(self, model) -> dict[str, Any]:
        """Digest of the float32 gradient partitions the optimizer consumes, or an empty dict.

        On an offload tier the CPU optimizer reads a gradient held alongside its own float32
        partition, not the (already consumed) ``param.grad``; the engine's global grad norm alone
        can match while the partitions the update is computed from differ.
        """
        return {}

    def engine_grad_partition_layout(self, model) -> dict[str, Any]:
        """Where each parameter sits inside the engine's flat gradient partition, or an empty dict.

        Turns a digest's differing range into parameter names; only strategies that own a flat
        partition have one to report.
        """
        return {}

    def take_engine_step_probe(self) -> dict[str, Any]:
        """The digests bracketing the update this strategy last performed, consumed once.

        A strategy that owns the update runs it inside its own backward, so it records around the
        update itself; a loop-side digest would see an already-updated master on both sides.
        """
        return {}

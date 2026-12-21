# Copyright (c) ModelScope Contributors. All rights reserved.
"""Entry points for refitting a quantized vLLM engine: startup patching, quantization of the outgoing
weight stream, the load, and the prepare/finalize pair bracketing a bucketed transfer.
refer: verl (``verl/utils/vllm/vllm_quant_utils.py``)."""
import functools
import glob
import json
import os
import torch
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from twinkle import get_logger
from .checks import targets_routed_experts
from .fp8_kernel import scaled_fp8_blockwise, scaled_fp8_per_tensor
from .mxfp4_kernel import quantize_mxfp4_e2m1
from .vllm_fp8 import build_fp8_method_patchers, process_fp8_weights_after_loading, stage_fp8_params_for_loading
from .vllm_mxfp4 import (DEEPSEEK_V4_FAMILY_MODEL_TYPES, has_mxfp4_experts, is_deepseek_v4_model,
                         is_deepseek_v41_model, model_family_type, process_mxfp4_moe_weights_after_loading,
                         stage_mxfp4_moe_params_for_loading)

logger = get_logger()


@dataclass
class _QuantState:
    # Caches which parameter names map to an FP8 weight, so the module lookup
    # behind that decision runs once per name rather than once per sync.
    seen_params: Set[str] = field(default_factory=set)
    fp8_param_names: Set[str] = field(default_factory=set)
    vllm_patches: List[Any] = field(default_factory=list)


_quant_state = _QuantState()


def _online_fp8_weight_keys(quant_config):
    """Yield the weight QuantKeys an ``OnlineQuantizationConfig`` resolves to, covering the
    ``linear``/``moe`` specs and per-layer ``targets`` overrides via vLLM's shorthand table."""
    args = getattr(quant_config, 'args', None)
    if args is None:
        return
    for attr in ('linear', 'moe'):
        spec = getattr(args, attr, None)
        if spec is not None:
            yield getattr(spec, 'weight', None)
    targets = getattr(args, 'targets', None)
    if targets:
        from vllm.config.quantization import _ONLINE_SHORTHANDS
        for shorthand in targets.values():
            sub = _ONLINE_SHORTHANDS.get(shorthand)
            if sub is None:
                continue
            for attr in ('linear', 'moe'):
                spec = getattr(sub, attr, None)
                if spec is not None:
                    yield getattr(spec, 'weight', None)


def is_quantized_sync_model(vllm_config) -> bool:
    """Whether weight sync into this engine has to go through quantization: a block-FP8 quant config,
    an online FP8 config, or a DeepSeek-V4 model."""
    if vllm_config is None:
        return False

    quant_config = getattr(vllm_config, 'quant_config', None)
    if quant_config is not None:
        try:
            from vllm.model_executor.layers.quantization.fp8 import Fp8Config
            if isinstance(quant_config, Fp8Config):
                return True
        except ImportError:
            pass
        try:
            from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
            if isinstance(quant_config, OnlineQuantizationConfig):
                from vllm.model_executor.layers.quantization.utils.quant_utils import (kFp8Static128BlockSym,
                                                                                       kFp8StaticChannelSym,
                                                                                       kFp8StaticTensorSym)
                fp8_keys = {kFp8StaticTensorSym, kFp8Static128BlockSym, kFp8StaticChannelSym}
                if any(key in fp8_keys for key in _online_fp8_weight_keys(quant_config)):
                    return True
        except ImportError:
            pass

    model_config = getattr(vllm_config, 'model_config', None)
    hf_config = getattr(model_config, 'hf_config', None)
    if hf_config is not None:
        if getattr(hf_config, 'model_type', None) in DEEPSEEK_V4_FAMILY_MODEL_TYPES:
            return True
        text_config = getattr(hf_config, 'text_config', None)
        if getattr(text_config, 'model_type', None) in DEEPSEEK_V4_FAMILY_MODEL_TYPES:
            return True
    if model_family_type(model_config) in DEEPSEEK_V4_FAMILY_MODEL_TYPES:
        return True

    return False


@functools.cache
def _resolve_moe_classes():
    """Resolve the module classes that hold fused expert weights.

    ``FusedMoE`` may be a factory function (not a class) since vLLM 0.24, so isinstance would raise;
    callers duck-type. Resolved on first use so importing the package never loads vLLM.
    """
    stop_classes: List[type] = []
    weight_classes: List[type] = []

    try:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    except ImportError:
        FusedMoE = None

    if isinstance(FusedMoE, type):
        stop_classes.append(FusedMoE)
        weight_classes.append(FusedMoE)
    else:
        try:
            from vllm.model_executor.layers.fused_moe import RoutedExperts
            if isinstance(RoutedExperts, type):
                stop_classes.append(RoutedExperts)
                weight_classes.append(RoutedExperts)
        except ImportError:
            pass
        try:
            from vllm.model_executor.layers.fused_moe import MoERunner
            if isinstance(MoERunner, type):
                stop_classes.append(MoERunner)
        except ImportError:
            pass

    return tuple(stop_classes), tuple(weight_classes)


def _is_expert_weight_module(module) -> bool:
    """Whether ``module`` directly owns fused expert weights (``w13_weight`` / ``w2_weight``);
    falls back to duck typing when the concrete classes cannot be imported."""
    if isinstance(module, _resolve_moe_classes()[1]):
        return True
    return hasattr(module, 'w13_weight') and hasattr(module, 'w2_weight')


def _is_fused_moe_block(module) -> bool:
    """Whether traversal must stop here: name parts below a fused-MoE block (expert index, projection
    name) are not real submodules -- vLLM's fused weight loader consumes them."""
    if isinstance(module, _resolve_moe_classes()[0]):
        return True
    return hasattr(module, 'routed_experts') or _is_expert_weight_module(module)


def _resolve_expert_weight_module(module):
    """Return the submodule that actually owns the fused expert weights: the ``routed_experts`` child
    on newer vLLM, the module itself on older versions."""
    routed_experts = getattr(module, 'routed_experts', None)
    if routed_experts is not None:
        return routed_experts
    return module


def _to_vllm_param_name(model, name: str) -> Optional[str]:
    """Translate an HF checkpoint name into the vLLM name via the model's own ``hf_to_vllm_mapper``
    (``load_weights`` maps every name before resolving). Returns ``None`` when the mapper drops the
    name, i.e. the weight is not loaded into this model at all."""
    mapper = getattr(model, 'hf_to_vllm_mapper', None)
    if mapper is None:
        return name
    try:
        return mapper._map_name(name)
    except Exception as e:  # noqa: BLE001 - private API; fall back to the raw name
        logger.debug(f'hf_to_vllm_mapper could not map {name!r} ({e}); using the name as given.')
        return name


def _walk_to_module(model, name: str):
    """Walk to the module owning ``name``, or None if the path does not exist."""
    path_parts = name.split('.')
    module_path = path_parts[:-1]

    packed_modules_mapping = getattr(model, 'packed_modules_mapping', None) or {}
    reversed_mapping = {
        original_name: fused_name
        for fused_name, original_names_list in packed_modules_mapping.items()
        for original_name in original_names_list
    }
    if module_path and module_path[-1] in reversed_mapping:
        module_path[-1] = reversed_mapping[module_path[-1]]

    current_module = model
    try:
        for part in module_path:
            if _is_fused_moe_block(current_module):
                return _resolve_expert_weight_module(current_module)
            elif isinstance(current_module, torch.nn.ModuleList):
                current_module = current_module[int(part)]
            else:
                current_module = getattr(current_module, part)
    except (AttributeError, IndexError, ValueError):
        return None
    return _resolve_expert_weight_module(current_module)


def get_module_from_param_name(model, name: str):
    """Walk ``model`` to the module owning the parameter called ``name`` (HF names are mapped through
    ``hf_to_vllm_mapper``; packed modules are reached via ``packed_modules_mapping`` in reverse).

    Raises when neither spelling resolves: treating an unresolved weight as un-quantized would
    silently load BF16 into a quantized parameter.
    """
    mapped = _to_vllm_param_name(model, name)
    if mapped is None:
        # The model's own mapper drops this weight, so it is not loaded here at all.
        return None

    module = _walk_to_module(model, mapped)
    if module is None and mapped != name:
        # Some models already hand us vLLM names; try that spelling before giving up.
        module = _walk_to_module(model, name)
    if module is None:
        raise KeyError(f'Cannot resolve parameter {name!r} (mapped to {mapped!r}) to a module of '
                       f'{type(model).__name__}. Refusing to guess: treating it as un-quantized would '
                       'silently load a BF16 tensor into a quantized parameter.')
    return module


# Leaf names that can be FP8 weights: dense/per-expert weights end in "weight"; packed fused-MoE
# expert params use projection names with no suffix (mirrors verl's _FP8_CANDIDATE_LEAVES).
_FP8_CANDIDATE_LEAVES = frozenset({'gate_up_proj', 'down_proj'})


def _owning_module(name: str, model, drafter):
    """The module whose parameter ``name`` is: on ``model``, else on the drafter.

    The speculative drafter is a separate module tree with its own mapper; a name the target cannot
    walk (or its mapper drops) is retried there, and the drafter's KeyError propagates.
    """
    try:
        module = get_module_from_param_name(model, name)
    except KeyError:
        if drafter is None:
            raise
        return get_module_from_param_name(drafter, name)
    if module is None and drafter is not None:
        return get_module_from_param_name(drafter, name)
    return module


def is_fp8_weight(name: str, model, drafter=None) -> bool:
    """Whether the weight called ``name`` must be quantized before loading.

    Decided from the owning module's actual parameter dtype, not the name; the leaf-name pre-screen
    is only a cheap filter. ``drafter`` is the speculative draft model, when the engine has one.
    """
    if name in _quant_state.fp8_param_names:
        return True
    if name in _quant_state.seen_params:
        return False

    _quant_state.seen_params.add(name)
    # Cheap pre-screen before the module walk: skip bias/embedding/norm leaves. Dense and
    # per-expert weights end in "weight"; packed fused-MoE experts use gate_up_proj/down_proj.
    leaf = name.rsplit('.', 1)[-1]
    if not (name.endswith('weight') or leaf in _FP8_CANDIDATE_LEAVES):
        return False

    from vllm.model_executor.layers.linear import LinearBase

    module = _owning_module(name, model, drafter)
    if module is None:
        # vLLM's own mapper drops this weight, so the engine never loads it.
        return False
    is_fp8_linear = (
        isinstance(module, LinearBase) and getattr(module, 'weight', None) is not None
        and module.weight.dtype == torch.float8_e4m3fn)
    is_fp8_moe = (
        _is_expert_weight_module(module) and module.w13_weight.dtype == torch.float8_e4m3fn
        and module.w2_weight.dtype == torch.float8_e4m3fn)

    if is_fp8_linear or is_fp8_moe:
        _quant_state.fp8_param_names.add(name)
        return True
    return False


_OWNER_MAPPERS: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()


def _owner_mappers(owner) -> List[Any]:
    """The ``hf_to_vllm_mapper``s reachable from ``owner``, its own first.

    Stacked shard metadata may live on nested submodules, so the module tree is scanned too;
    the scan is cached per owner (weakly).
    """
    try:
        cached = _OWNER_MAPPERS.get(owner)
    except TypeError:  # unhashable owner: scan without caching
        cached = None
    if cached is not None:
        return cached
    mappers: List[Any] = []
    queue = [owner]
    seen: Set[int] = set()
    while queue:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        mapper = getattr(cur, 'hf_to_vllm_mapper', None)
        if mapper is not None and not any(mapper is m for m in mappers):
            mappers.append(mapper)
        # ``_modules`` through getattr: nn.Module raises AttributeError for a partially-initialized
        # module, and a CUDAGraphWrapper forwards the lookup to the wrapped model.
        children = getattr(cur, '_modules', None)
        if isinstance(children, dict):
            queue.extend(children.values())
    try:
        _OWNER_MAPPERS[owner] = mappers
    except TypeError:
        pass
    return mappers


def _resolve_shard_id(name: str, model, drafter):
    """The fused-shard id the engine assigns to an HF weight name, or ``None`` for a non-packed weight.

    The model's ``hf_to_vllm_mapper`` is authoritative (it carries stacked shard metadata); the reverse
    ``packed_modules_mapping`` position is the fallback for mappers that fuse by name only.
    """
    from vllm.model_executor.models.utils import WeightsMapper

    # ``_map_name_with_shard`` is a private vLLM API: if a rename skips every mapper, the fallback
    # carries no stacked-shard metadata, so refuse instead of silently degrading.
    if not hasattr(WeightsMapper, '_map_name_with_shard'):
        import vllm

        raise RuntimeError(f"vLLM {getattr(vllm, '__version__', '?')} WeightsMapper no longer has "
                           "'_map_name_with_shard'; the per-tensor FP8 weight sync cannot resolve the shard of a "
                           'fused weight. Update the shard lookup in quant_sync/manager.py to the new vLLM API.')

    for owner in (model, drafter):
        if owner is None:
            continue
        for mapper in _owner_mappers(owner):
            map_with_shard = getattr(mapper, '_map_name_with_shard', None)
            if map_with_shard is None:
                continue
            result = map_with_shard(name)
            if result is not None and result[1] is not None:
                return result[1]

    # The packed components are module names, not the trailing parameter leaf:
    # '...in_proj_qkv.weight' packs under 'in_proj_qkv', so strip '.weight' first.
    stem = name[:-len('.weight')] if name.endswith('.weight') else name
    leaf = stem.rsplit('.', 1)[-1]
    for owner in (model, drafter):
        if owner is None:
            continue
        mapping = getattr(owner, 'packed_modules_mapping', None) or {}
        for components in mapping.values():
            if leaf in components:
                return components.index(leaf)
    return None


def _per_tensor_shard_widths(name: str, module, model, drafter, rows: Optional[int] = None) -> List[int]:
    """The logical widths that tile the rows of the weight actually being synced.

    A packed component resolves onto its fused module, whose widths cover the whole pack; only the
    shard's subset applies. A tuple shard spanning several matrices collapses to ONE per-tensor band:
    vLLM's per-tensor loader fills every slot of a multi-index shard with a single scalar scale.
    """
    logical_widths = list(module.logical_widths)
    shard_id = _resolve_shard_id(name, model, drafter)
    if shard_id is None:
        return logical_widths
    if isinstance(shard_id, str):
        shard_id = {'q': 0, 'k': 1, 'v': 2}.get(shard_id, shard_id)
    if isinstance(shard_id, tuple):
        indices = list(shard_id)
    elif isinstance(shard_id, int):
        indices = [shard_id]
    else:
        return logical_widths
    widths = [logical_widths[i] for i in indices]
    if len(widths) > 1:
        widths = [sum(widths)]
    if rows is not None and sum(widths) != rows and sum(logical_widths) == rows:
        # The outgoing tensor already spans the whole pack (a fused-on-disk name can substring-match
        # a stacked entry); shrinking it would break the kernel's tiling guard.
        return logical_widths
    return widths


def _engine_weight_block_size(quant_config) -> Optional[Tuple[int, int]]:
    """The block layout the ENGINE built its FP8 layers with; ``None`` means per-tensor scales.
    Read off the engine's own quant config, never defaulted."""
    block_size = getattr(quant_config, 'weight_block_size', None)
    if block_size is None and isinstance(quant_config, dict):
        block_size = quant_config.get('weight_block_size')
    return (int(block_size[0]), int(block_size[1])) if block_size else None


_CHECKPOINT_SCALES: Dict[str, Dict[str, torch.Tensor]] = {}


def load_checkpoint_scales(model_dir: str) -> Dict[str, torch.Tensor]:
    """The checkpoint's ``*.scale`` tensors, keyed by the ``*.weight`` they belong to.

    A weight is block-quantized exactly when the checkpoint carries a sibling ``.scale``; geometry
    and dtype come from that source scale (NVIDIA Megatron-Bridge's criterion). Small and cached
    per ``model_dir``.
    """
    cached = _CHECKPOINT_SCALES.get(model_dir)
    if cached is not None:
        return cached

    from safetensors import safe_open
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    scales: Dict[str, torch.Tensor] = {}

    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)['weight_map']
        by_shard: Dict[str, List[str]] = {}
        for key, shard in weight_map.items():
            if key.endswith('.scale'):
                by_shard.setdefault(shard, []).append(key)
        shards = {os.path.join(model_dir, shard): keys for shard, keys in by_shard.items()}
    else:
        # An unsharded checkpoint has no index: read keys from the shards themselves; treating that
        # as "no scales" would stream every weight unquantized into FP8 parameters.
        files = sorted(glob.glob(os.path.join(model_dir, '*.safetensors')))
        if not files:
            logger.warning(f'No safetensors under {model_dir!r}; cannot tell which weights are block-quantized.')
            _CHECKPOINT_SCALES[model_dir] = scales
            return scales
        shards = {}
        for path in files:
            with safe_open(path, framework='pt') as f:
                shards[path] = [key for key in f.keys() if key.endswith('.scale')]

    for path, keys in shards.items():
        if not keys:
            continue
        with safe_open(path, framework='pt') as f:
            for key in keys:
                scales[key[:-len('.scale')] + '.weight'] = f.get_tensor(key)
    logger.info(f'Loaded {len(scales)} checkpoint block scales from {model_dir!r} to drive weight-sync quantization.')
    _CHECKPOINT_SCALES[model_dir] = scales
    return scales


def _quantize_like_source_scale(weight: torch.Tensor, source_scale: torch.Tensor,
                                name: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to FP8 on the grid ``source_scale`` describes: block size from the scale's
    geometry, UE8M0 source dtype forces power-of-two scales. Unmodelled layouts fail loudly."""
    if weight.ndim != 2:
        raise RuntimeError(f'Block-FP8 export expects a 2D weight for {name!r}, got {weight.ndim}D')
    if source_scale.ndim != 2:
        raise RuntimeError(f'Unsupported scale rank for {name!r}: scale={tuple(source_scale.shape)}')

    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    block_m = -(-rows // scale_rows)
    block_n = -(-cols // scale_cols)
    expected = (-(-rows // block_m), -(-cols // block_n))
    if (scale_rows, scale_cols) != expected:
        raise RuntimeError(f'Unsupported block-FP8 scale geometry for {name!r}: weight={tuple(weight.shape)} '
                           f'scale={tuple(source_scale.shape)} implies blocks {(block_m, block_n)}')

    use_ue8m0 = source_scale.dtype == torch.float8_e8m0fnu
    param_lp, param_scale = scaled_fp8_blockwise(weight, weight_block_size=[block_m, block_n], use_ue8m0=use_ue8m0)
    return param_lp, param_scale


def _quant_deepseek_v4_weights(weights: Iterable[Tuple[str, torch.Tensor]],
                               model,
                               quant_config,
                               dtype: torch.dtype,
                               model_dir: Optional[str],
                               experts_staged: bool = False) -> Iterator[Tuple[str, torch.Tensor]]:
    """Prepare a DeepSeek-V4 stream for ``load_weights``.

    * Packed routed experts (int8 / float8_e8m0fnu) pass through viewed as uint8 bytes.
    * High-precision routed experts are re-quantized to MXFP4 on their checkpoint ``.scale`` grid
      (value-exact for untouched experts; small LoRA deltas fall below the grid step and are
      refused upstream by ``check_mxfp4_experts_are_syncable``).
    * Any weight with a sibling checkpoint ``.scale`` is quantized on that scale's grid; UE8M0
      scales are powers of two, so untouched weights are reproduced exactly.
    """
    # Only ``expert_dtype=fp4`` builds MXFP4 experts; block-FP8 experts requantize through the
    # sibling-scale path like any other dense weight.
    experts_are_mxfp4 = has_mxfp4_experts(model)
    is_v41 = is_deepseek_v41_model(model)
    # DeepSeek-V4.1 exports already use the official quantized layout, so the stream passes
    # through without re-quantization or the ~20 GiB checkpoint scale table.
    checkpoint_scales = load_checkpoint_scales(model_dir) if (model_dir and not is_v41) else {}
    if not is_v41 and not checkpoint_scales:
        logger.warning_once(
            'No checkpoint block scales are available, so no DeepSeek-V4 weight can be quantized on the way to the '
            'rollout engine. The engine would keep serving its initial weights while training moved on. Pass the '
            'model directory through to the weight sync.')
    quantized = 0
    carried_experts = 0

    for name, weight in weights:
        is_routed_expert = '.experts.' in name
        if is_routed_expert and weight.dtype in (torch.int8, torch.float8_e8m0fnu):
            if not experts_staged:
                raise RuntimeError(
                    f'{name!r} arrived as packed expert bytes, but the routed experts were not staged for this '
                    'reload. Packed bytes are in checkpoint layout, so loading them would overwrite the live '
                    'kernel-layout storage. The engine has no MXFP4 experts to stage, so this stream should not '
                    'carry packed expert bytes.')
            yield (name, weight.view(torch.uint8))
            continue
        if (is_routed_expert and experts_are_mxfp4 and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)):
            source_scale = checkpoint_scales.get(name)
            if source_scale is None:
                if is_v41:
                    if model_dir:
                        checkpoint_scales = load_checkpoint_scales(model_dir)
                    source_scale = checkpoint_scales.get(name)
                if source_scale is None:
                    raise RuntimeError(
                        f'No checkpoint scale for routed expert {name!r}, so its MXFP4 block geometry is unknown. '
                        'Guessing it would silently corrupt the expert; pass the model directory through to the '
                        'weight sync so the scales can be read.')
            packed, expert_scale = quantize_mxfp4_e2m1(weight, source_scale.to(weight.device), name=name)
            carried_experts += 1
            # vLLM's DeepSeek-V4 fp4 mapper rewrites ``experts.N.wX.scale`` to
            # ``wX.weight_scale``, so the checkpoint's own name is what to emit.
            yield (name, packed)
            yield (name[:-len('.weight')] + '.scale', expert_scale)
            del weight, packed, expert_scale
            continue

        if is_v41:
            # Dense quantized weights/scales and ordinary BF16 weights all pass through:
            # the vLLM mapper translates ``.scale`` to the MXFP8 linear scale name.
            yield (name, weight)
            continue

        source_scale = checkpoint_scales.get(name)
        if source_scale is None:
            yield (name, weight)
            continue

        param_lp, param_scale = _quantize_like_source_scale(weight.to(dtype), source_scale.to(weight.device), name)
        quantized += 1
        yield (name, param_lp)
        yield (name + '_scale_inv', param_scale)
        del weight, param_lp, param_scale

    if quantized:
        logger.info_once(f'Quantized {quantized} DeepSeek-V4 weights to block-FP8 for the rollout engine.')

    if carried_experts:
        logger.info_once(f'Quantized {carried_experts} DeepSeek-V4 routed-expert tensors to MXFP4 for the rollout '
                         'engine.')


def _is_online_quant_method(module) -> bool:
    """Whether the owning layer quantizes itself in ``process_weights_after_loading``.

    Online quant methods derive the FP8 weight and scale from the checkpoint-dtype buffer at
    post-load time; pre-quantizing on the sender side would be quantized a second time.
    """
    quant_method = getattr(module, 'quant_method', None)
    return bool(getattr(quant_method, 'uses_meta_device', False))


def quant_weights(weights: Iterable[Tuple[str, torch.Tensor]],
                  model,
                  quant_config,
                  dtype: torch.dtype = torch.bfloat16,
                  model_dir: Optional[str] = None,
                  experts_staged: bool = False,
                  drafter=None) -> Iterator[Tuple[str, torch.Tensor]]:
    """Quantize an outgoing weight stream to what the engine's layers expect.

    Yields ``(name, tensor)`` lazily, each weight is dropped as soon as it has been handed
    downstream. ``drafter`` (the speculative draft model, if any) is only consulted to find
    the module a weight belongs to; the stream itself is unchanged.
    """
    if is_deepseek_v4_model(model):
        yield from _quant_deepseek_v4_weights(
            weights, model, quant_config, dtype, model_dir, experts_staged=experts_staged)
        return

    _quant_state.seen_params.clear()
    _quant_state.fp8_param_names.clear()
    weight_block_size = _engine_weight_block_size(quant_config)

    for name, weight in weights:
        if not is_fp8_weight(name, model, drafter=drafter):
            yield (name, weight)
            continue

        module = _owning_module(name, model, drafter)
        if _is_online_quant_method(module):
            # Online-quantized layer: stream the checkpoint-dtype weight and let the engine's own
            # post-load hook quantize it; no sibling scale is emitted (the hook recomputes it).
            yield (name, weight.to(dtype))
            del weight
            continue

        if weight_block_size is None:
            # A per-tensor engine: ``<name>_scale`` holds one scale per logical matrix of the layer
            # (three for a fused qkv), exactly the vector its ``PerTensorScaleParameter`` loads.
            if not name.endswith('weight') or getattr(module, 'logical_widths', None) is None:
                raise RuntimeError(
                    f'Per-tensor FP8 weight sync is implemented for dense linear layers only; {name!r} '
                    'belongs to {kind}. Use a block-quantized FP8 engine (weight_block_size) for it.'.format(
                        kind='a fused MoE layer' if module is not None else 'no resolvable layer'))
            widths = _per_tensor_shard_widths(name, module, model, drafter, rows=weight.shape[0])
            param_lp, param_scale = scaled_fp8_per_tensor(weight.to(dtype), widths)
            yield (name, param_lp)
            yield (name + '_scale', param_scale)
            del weight, param_lp, param_scale
            continue

        param_lp, param_scale = scaled_fp8_blockwise(weight.to(dtype), weight_block_size=weight_block_size)
        # No squeeze: the kernel returns the exact block grid; squeezing would destroy a legitimate
        # size-1 block dim (a weight with N <= block_size).

        yield (name, param_lp)
        yield (name + '_scale_inv', param_scale)

        del weight, param_lp, param_scale


def _adapter_stage_scope(model, peft_config: Optional[dict]) -> Tuple[bool, Optional[List[str]]]:
    """Whether an adapter refit writes experts, and the engine leaf modules it writes."""
    targets = (peft_config or {}).get('target_modules')
    if not isinstance(targets, (list, tuple, set)) or not targets:
        return True, None
    names = sorted({str(name).rsplit('.', 1)[-1] for name in targets})
    engine_leaves = {name.rsplit('.', 1)[-1] for name, _ in model.named_modules()}
    return targets_routed_experts(names), names if engine_leaves.intersection(names) else None


def prepare_quanted_weights_for_loading(model, peft_config: Optional[dict] = None) -> Dict[str, Any]:
    """Restore quantized params to the layout their ``weight_loader`` expects.

    Must run once before the first bucket; pairs with ``process_quanted_weights_after_loading``.
    Staging is limited to the modules the refit writes; an adapter sync skips untouched experts.
    """
    stage_scope, module_names = _adapter_stage_scope(model, peft_config)
    stage_experts = has_mxfp4_experts(model) and stage_scope
    return {
        'fp8_layers': stage_fp8_params_for_loading(model, only_modules=module_names),
        'mxfp4_moe_modules': stage_mxfp4_moe_params_for_loading(model) if stage_experts else [],
        'experts_staged': stage_experts,
    }


def process_quanted_weights_after_loading(model, reload_state: Optional[Dict[str, Any]]) -> None:
    """Re-apply the inference layout undone by ``prepare_quanted_weights_for_loading``."""
    reload_state = reload_state or {}
    process_fp8_weights_after_loading(
        reload_state.get('fp8_layers') or [], model=model, loaded_params=reload_state.get('loaded_params'))
    process_mxfp4_moe_weights_after_loading(reload_state.get('mxfp4_moe_modules') or [])


def load_quanted_weights(weights: Iterable[Tuple[str, torch.Tensor]],
                         model,
                         quant_config,
                         dtype: torch.dtype = torch.bfloat16,
                         model_dir: Optional[str] = None,
                         reload_state: Optional[Dict[str, Any]] = None,
                         drafter=None):
    """Quantize ``weights`` and load them into a quantized vLLM model.

    With a speculative ``drafter`` the same quantized stream is handed to it too; its
    ``load_weights`` keeps only what it owns.
    """
    experts_staged = (reload_state or {}).get('experts_staged', False)
    weights_quantized = quant_weights(
        weights, model, quant_config, dtype=dtype, model_dir=model_dir, experts_staged=experts_staged, drafter=drafter)
    if drafter is not None:
        # Consumed twice (target, then drafter): materialised for that span only.
        weights_quantized = list(weights_quantized)

    # Temporarily restore each parameter's vLLM subclass: some models dispatch on the parameter
    # type to pick the weight loader, and post-load hooks rebuilt these as plain Parameters.
    restored = []
    for _, param in model.named_parameters():
        subclass_type = getattr(param, 'subclass_type', None)
        if subclass_type is not None and param.__class__ is not subclass_type:
            restored.append((param, param.__class__))
            param.__class__ = subclass_type
    try:
        loaded_params = model.load_weights(weights_quantized)
        if drafter is not None:
            from ..vllm_worker_extension import TwinkleWorkerExtension

            TwinkleWorkerExtension.feed_drafter(drafter, weights_quantized)
    finally:
        for param, orig_type in restored:
            param.__class__ = orig_type

    if reload_state is not None:
        # Accumulated, not assigned (the server worker calls this per bucket): a staged layer that
        # received nothing must not be re-derived -- its staged view misreads packed scale bytes (NaN).
        previous = reload_state.get('loaded_params') or ()
        reload_state['loaded_params'] = set(previous) | set(loaded_params or ())

    return loaded_params


def vllm_version_ge(min_version: str) -> bool:
    """Whether the installed vLLM is at least ``min_version`` (a dev build counts as latest)."""
    try:
        import vllm
    except ImportError:
        return False
    version_str = getattr(vllm, '__version__', None)
    if not version_str or 'dev' in version_str:
        return True
    from packaging import version
    return version.parse(version_str) >= version.parse(min_version)


def _apply_unpinned_sleep_backup_patch() -> None:
    """Use exact-size pageable host backups; pinned allocations round up to powers of two."""
    try:
        from vllm.device_allocator import cumem  # lazy: optional vLLM allocator patch
    except Exception:
        return
    if getattr(cumem, 'PIN_MEMORY', False):
        cumem.PIN_MEMORY = False
        logger.info('Disabled pinned host memory for sleep-mode weight backups (exact-size copies).')


def apply_vllm_quant_patches() -> None:
    """Install the vLLM patches the refit path depends on. Must run pre-engine, in the vLLM worker
    subprocess: the patched post-load hooks record each layer's checkpoint layout during initial load."""
    _apply_unpinned_sleep_backup_patch()
    if _quant_state.vllm_patches:
        logger.debug('vLLM quantization patches are already applied.')
        return

    try:
        patchers = build_fp8_method_patchers(vllm_version_ge('0.20.0'))
    except ImportError as e:
        logger.warning(f'Could not build the vLLM FP8 refit patches, quantized weight sync may fail: {e}')
        return

    for patcher in patchers:
        patcher.start()
        _quant_state.vllm_patches.append(patcher)
    logger.info('Applied vLLM FP8 quantization patches for RL weight sync.')

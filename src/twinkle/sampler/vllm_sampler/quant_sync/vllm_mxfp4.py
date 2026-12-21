# Copyright (c) ModelScope Contributors. All rights reserved.
"""Refit support for vLLM's ``Mxfp4MoEMethod`` (DeepSeek-V4 routed experts): stage checkpoint-layout
buffers for the reload, then replay the backend's conversion and fold it back into the live storage
so CUDA-graph-captured addresses stay put. refer: verl (``verl/utils/vllm/vllm_fp4_utils.py``)."""
import torch
from typing import Iterable, List, Optional, Tuple
from unittest.mock import patch

from twinkle import get_logger

logger = get_logger()

_MXFP4_SF_BLOCK = 32
_MXFP4_LIVE_ATTR = '_swift_mxfp4_live_params'


DEEPSEEK_V4_FAMILY_MODEL_TYPES = frozenset({
    'deepseek_v4', 'deepseek_v4_text', 'deepseek_v41', 'deepseek_v41_text'
})


def model_family_type(model) -> Optional[str]:
    """The DeepSeek model_type on ``model``'s config chain, or None if absent."""
    if model is None:
        return None
    config = getattr(model, 'config', None)
    for obj in (model, config, getattr(config, 'hf_config', None), getattr(model, 'hf_config', None)):
        model_type = getattr(obj, 'model_type', None)
        if model_type:
            return model_type
    text_config = getattr(config, 'text_config', None)
    return getattr(text_config, 'model_type', None)


def is_deepseek_v41_model(model) -> bool:
    """Whether ``model`` is a DeepSeek-V4.1 (composite or text) model."""
    model_type = model_family_type(model)
    return model_type in ('deepseek_v41', 'deepseek_v41_text')


def is_deepseek_v4_model(model) -> bool:
    """Whether ``model`` is a DeepSeek-V4 family model (V4 or V4.1)."""
    return model_family_type(model) in DEEPSEEK_V4_FAMILY_MODEL_TYPES


def iter_deepseek_v4_weights(weights: Iterable[Tuple[str, torch.Tensor]]) -> Iterable[Tuple[str, torch.Tensor]]:
    """Pass the refit stream through untouched apart from a dtype reinterpret: packed expert tensors
    are viewed as the raw ``uint8`` bytes ``Mxfp4MoEMethod`` allocated."""
    for name, weight in weights:
        if '.experts.' in name and weight.dtype in (torch.int8, torch.float8_e8m0fnu):
            weight = weight.view(torch.uint8)
        yield name, weight


def _is_mxfp4_fused_moe_module(module) -> bool:
    try:
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    except ImportError:
        return False

    return isinstance(module, RoutedExperts) and isinstance(getattr(module, 'quant_method', None), Mxfp4MoEMethod)


def trainable_mxfp4_expert_modules(model) -> List[str]:
    """LoRA-adapted routed-expert modules on the training side, matched by module path;
    ``shared_experts`` are excluded (block-FP8, requantized exactly)."""
    adapted = []
    for name, module in model.named_modules():
        if 'experts' not in name or 'shared_experts' in name:
            continue
        if hasattr(module, 'lora_A') or hasattr(module, 'lora_B'):
            adapted.append(name)
    return adapted


def check_mxfp4_experts_are_syncable(model,
                                     tuner_type: Optional[str],
                                     engine_model=None,
                                     sleep_level: Optional[int] = None) -> None:
    """Raise on the two engine/training combinations the MXFP4 expert sync cannot serve:
    ``sleep_level=2`` (discards engine parameters) and a LoRA adapter on the experts (a merged delta
    falls below the FP4 grid step). ``engine_model`` (the rollout side) decides whether this applies;
    the training-side ``model`` holds BF16 experts either way."""
    if not has_mxfp4_experts(engine_model):
        return

    if sleep_level == 2:
        raise NotImplementedError(
            'sleep_level=2 discards the rollout engine parameters (vLLM only saves named_buffers across a level-2 '
            'sleep). This is not validated with the DeepSeek-V4 MXFP4 expert sync and historically brought the '
            'experts back as uninitialized memory, so the rollout emitted garbage from the first token. Use '
            '--sleep_level 1, which offloads the engine weights to host memory and restores them on wake.')

    if tuner_type in ('lora', 'lora_llm'):
        # A merged LoRA delta (~1e-4 relative) is far below E2M1's grid step (~40% of the mean
        # weight magnitude): re-packing would replace the update with quantization noise.
        adapted = trainable_mxfp4_expert_modules(model)
        if adapted:
            shown = ', '.join(adapted[:3]) + (' ...' if len(adapted) > 3 else '')
            raise NotImplementedError(
                f'LoRA is attached to {len(adapted)} routed-expert module(s) ({shown}), but the rollout engine '
                'serves these routed experts as MXFP4, where a merged delta cannot be synchronized. Restrict the '
                'adapter to the attention projections, e.g. --target_modules linear_q_down_proj linear_q_up_proj '
                'linear_kv_proj linear_proj, rather than all-linear.')
        return

    # Full-parameter training updates the routed experts and the sync carries them: each expert is
    # re-packed onto its checkpoint scale's grid and staged back into the engine's kernel layout.
    logger.info_once(f'Full-parameter training (tuner_type={tuner_type!r}) will sync the DeepSeek-V4 routed experts '
                     'by re-quantizing them to MXFP4 each step. Watch rollout_correction/kl to confirm the rollout '
                     'policy tracks training.')


def has_mxfp4_experts(model) -> bool:
    """Whether the built rollout engine serves its routed experts as MXFP4.

    Asked of the engine, not inferred from names: ``expert_dtype=fp4`` builds Mxfp4MoEMethod experts
    (cannot carry an update), while ``expert_dtype=fp8`` builds block-FP8 experts that sync exactly.
    """
    if model is None:
        return False
    return any(_is_mxfp4_fused_moe_module(module) for module in model.modules())


def _refittable_mxfp4_backends() -> tuple:
    """Backends whose weight conversion can be replayed onto live storage: the conversion must be a
    pure function of the checkpoint layout and publish through ``replace_parameter`` (the hook
    ``_replace_parameter_in_place`` intercepts). Triton backends are excluded -- their buffers are
    not reachable as parameters."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

    return (
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
    )


def _mxfp4_checkpoint_layout(module) -> dict:
    """Layout of the expert params before kernel post-processing rewrites them (mirrors
    ``Mxfp4MoEMethod.create_weights``). The third element is the ``quant_method`` tag the
    weight_loader dispatches on, which ``replace_parameter`` does not carry over."""
    quant_method = module.quant_method
    num_experts = quant_method.num_experts
    intermediate = quant_method.intermediate_size
    hidden = quant_method.hidden_size
    return {
        'w13_weight': ((num_experts, 2 * intermediate, hidden // 2), torch.uint8, None),
        'w2_weight': ((num_experts, hidden, intermediate // 2), torch.uint8, None),
        'w13_weight_scale': ((num_experts, 2 * intermediate, hidden // _MXFP4_SF_BLOCK), torch.uint8, 'block'),
        'w2_weight_scale': ((num_experts, hidden, intermediate // _MXFP4_SF_BLOCK), torch.uint8, 'block'),
        # Bias entries listed unconditionally (skipped when missing): leaving them out would let
        # Marlin's bias permute fall through to the real replace_parameter and move the buffer.
        'w13_bias': ((num_experts, 2 * intermediate), torch.bfloat16, None),
        'w2_bias': ((num_experts, hidden), torch.bfloat16, None),
    }


def _mxfp4_staging_data(param: torch.nn.Parameter, shape, dtype: torch.dtype) -> torch.Tensor:
    """Checkpoint-layout tensor for ``load_weights`` to write into; storage DISTINCT from the live
    parameter (a permutation backend replaying over aliased storage would permute already-permuted
    bytes). Initialised from the live storage so a skipped expert still replays from real data."""
    data = param.data
    shape = torch.Size(shape)
    if data.dtype == dtype and data.shape == shape:
        return data.clone()
    if data.is_contiguous() and data.numel() * data.element_size() == shape.numel() * dtype.itemsize:
        return data.flatten().view(dtype).reshape(shape).clone()
    # Zero rather than empty: a param the stream skips collapses the layer's output instead of
    # feeding the kernel whatever was left in freed memory.
    return torch.zeros(shape, dtype=dtype, device=param.device)


def _stage_mxfp4_moe_params(module) -> None:
    """Expose checkpoint-layout buffers without moving any live storage;
    ``_process_mxfp4_moe_params`` replays the backend's conversion and folds the result back."""
    live = {}
    for name, (shape, dtype, scale_kind) in _mxfp4_checkpoint_layout(module).items():
        param = getattr(module, name, None)
        if not isinstance(param, torch.nn.Parameter):
            continue
        live[name] = param

        staged = torch.nn.Parameter(_mxfp4_staging_data(param, shape, dtype), requires_grad=False)
        staged.weight_loader = module.weight_loader
        if scale_kind is not None:
            staged.quant_method = scale_kind
        setattr(module, name, staged)

    setattr(module, _MXFP4_LIVE_ATTR, live)


def _fold_into_live_param(layer, param_name: str, param: torch.nn.Parameter, new_data: torch.Tensor) -> None:
    """Copy a re-derived tensor into ``param``'s storage, byte-wise if dtypes differ (a backend may
    return the same bytes under a different dtype). Shape must still match."""
    new_bytes = new_data.numel() * new_data.element_size()
    live_bytes = param.numel() * param.element_size()

    if new_data.shape != param.shape or new_bytes != live_bytes:
        raise RuntimeError(f'mxfp4 refit re-derived {param_name} as {tuple(new_data.shape)}/{new_data.dtype} '
                           f'({new_bytes} bytes), but the live parameter is {tuple(param.shape)}/'
                           f'{param.dtype} ({live_bytes} bytes); its storage cannot be updated in place.')

    if new_data.data_ptr() == param.data_ptr():
        # The conversion reinterpreted the staged buffer in place; nothing to copy.
        pass
    elif new_data.dtype == param.dtype:
        param.data.copy_(new_data)
    else:
        # Same bytes under a different dtype: move the raw bytes and leave the live
        # parameter's dtype alone, because that is what the kernel reads through.
        param.data.view(torch.uint8).copy_(new_data.reshape(-1).view(torch.uint8).reshape(param.shape))

    setattr(layer, param_name, param)


def _replace_parameter_in_place(layer, param_name: str, new_data, prefer_copy: bool = False) -> None:
    """Fold post-processing output into the parameter the CUDA graph captured, reinstating it
    immediately: the kernel setup caches tensor references, so a later swap would leave the kernel
    pointing at the temporaries."""
    from vllm.model_executor.utils import replace_parameter

    live = getattr(layer, _MXFP4_LIVE_ATTR, None) or {}
    param = live.pop(param_name, None)
    if param is None or new_data is None:
        return replace_parameter(layer, param_name, new_data, prefer_copy)

    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    _fold_into_live_param(layer, param_name, param, new_data)


def _process_mxfp4_moe_params(module) -> None:
    from vllm.model_executor.layers.quantization import mxfp4 as vllm_mxfp4

    with patch.object(vllm_mxfp4, 'replace_parameter', _replace_parameter_in_place):
        module.quant_method.process_weights_after_loading(module)

    # Every staged param is consumed through the patched replace_parameter; a leftover means the
    # live storage was never refreshed.
    leftover = getattr(module, _MXFP4_LIVE_ATTR, None) or {}
    if hasattr(module, _MXFP4_LIVE_ATTR):
        delattr(module, _MXFP4_LIVE_ATTR)
    if leftover:
        raise RuntimeError(f'mxfp4 refit left {sorted(leftover)} un-reinstated; every backend listed in '
                           '_refittable_mxfp4_backends is expected to route each expert param through '
                           'replace_parameter.')


def stage_mxfp4_moe_params_for_loading(model) -> List[torch.nn.Module]:
    """Hand ``load_weights`` checkpoint-layout expert buffers; returns the staged modules for
    ``process_mxfp4_moe_weights_after_loading`` (empty when the model has no mxfp4 experts)."""
    staged_modules = []
    backends = set()
    supported = None
    for module in model.modules():
        if not _is_mxfp4_fused_moe_module(module):
            continue

        if supported is None:
            supported = _refittable_mxfp4_backends()

        backend = getattr(module.quant_method, 'mxfp4_backend', None)
        if backend not in supported:
            # Refusing beats skipping: an unsupported backend would quietly load checkpoint-layout
            # data into rewritten parameters and the rollout would drift silently.
            raise NotImplementedError(f'mxfp4 MoE refit does not support the {backend} backend selected by '
                                      f'{type(module).__name__}. Supported backends: '
                                      f"{', '.join(str(b) for b in supported)}.")

        _stage_mxfp4_moe_params(module)
        staged_modules.append(module)
        backends.add(backend)

    if staged_modules:
        backend_names = ', '.join(sorted(str(b) for b in backends))
        logger.info(f'Staged {len(staged_modules)} mxfp4 MoE modules for in-place refit (backends: {backend_names}).')
    return staged_modules


def process_mxfp4_moe_weights_after_loading(modules) -> None:
    """Repack the loaded experts into the kernel layout inside the live storage."""
    for module in modules:
        _process_mxfp4_moe_params(module)

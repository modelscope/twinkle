# Copyright (c) ModelScope Contributors. All rights reserved.
"""Pre-flight guards, decided from the checkpoint config before any GPU work: refuse sleep_level=2
with MXFP4 routed experts (a level-2 sleep discards engine parameters) and LoRA on the routed experts
of a quantized engine (the merged delta is far below the E2M1 grid step and becomes quantization noise)."""
from typing import Any, Optional

#: DeepSeek-V4 target names on the MLP / routed-expert stack only; attention projections are
#: deliberately absent -- an attention-only adapter is the supported LoRA shape on this model.
_EXPERT_TARGET_NAMES = frozenset({'all-linear', 'linear_fc1', 'linear_fc2'})


def _config_attr(hf_config: Any, name: str) -> Any:
    if hf_config is None:
        return None
    if isinstance(hf_config, dict):
        return hf_config.get(name)
    return getattr(hf_config, name, None)


def _quantization_config(hf_config: Any) -> Any:
    quant_config = _config_attr(hf_config, 'quantization_config')
    if quant_config is None:
        text_config = _config_attr(hf_config, 'text_config')
        quant_config = _config_attr(text_config, 'quantization_config')
    return quant_config


def _quant_method(hf_config: Any) -> Optional[str]:
    quant_config = _quantization_config(hf_config)
    if quant_config is None:
        return None
    if isinstance(quant_config, dict):
        return quant_config.get('quant_method')
    return getattr(quant_config, 'quant_method', None)


def _is_deepseek_v4_family(hf_config: Any, model_type: Optional[str]) -> bool:
    types = {'deepseek_v4', 'deepseek_v4_text', 'deepseek_v41', 'deepseek_v41_text'}
    if model_type in types:
        return True
    if _config_attr(hf_config, 'model_type') in types:
        return True
    text_config = _config_attr(hf_config, 'text_config')
    return _config_attr(text_config, 'model_type') in types


def _expert_dtype(hf_config: Any) -> Optional[str]:
    expert_dtype = _config_attr(hf_config, 'expert_dtype')
    if expert_dtype is not None:
        return expert_dtype
    quant_config = _quantization_config(hf_config)
    if isinstance(quant_config, dict):
        return quant_config.get('expert_dtype')
    return getattr(quant_config, 'expert_dtype', None)


def _targets_routed_experts(target_modules: Any) -> bool:
    """Whether the adapter's target set covers routed-expert linears; None adapts everything."""
    if target_modules is None:
        return True
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    return any(str(name).rsplit('.', 1)[-1] in _EXPERT_TARGET_NAMES for name in target_modules)


def check_quantized_weight_sync(hf_config: Any, model_type: Optional[str], tuner_config: Any,
                                rollout_config: Any) -> None:
    """Refuse the engine/training combinations the quantized refit cannot serve.

    No-op unless the rollout backend is vLLM and the policy is DeepSeek-V4, so it is safe to call
    unconditionally. ``model_type`` falls back to ``hf_config`` when not given explicitly.
    """
    backend = getattr(rollout_config, 'rollout_sampler', 'vllm')
    if backend != 'vllm':
        return
    if not _is_deepseek_v4_family(hf_config, model_type):
        return

    expert_dtype = _expert_dtype(hf_config)
    sleep_level = getattr(rollout_config, 'sleep_level', None)
    if expert_dtype == 'fp4' and sleep_level == 2:
        raise NotImplementedError(
            'sleep_level=2 discards the rollout engine parameters (vLLM only saves named_buffers across a '
            'level-2 sleep). DeepSeek-V4 serves its routed experts as MXFP4, which the level-2 wake brings '
            'back as uninitialized memory, so the rollout emits garbage from the first token. Use '
            'sleep_level=1, which offloads the engine weights to host memory and restores them on wake.')

    tuner = getattr(tuner_config, 'tuner', None)
    if tuner != 'lora':
        return
    # A full-precision engine loads the BF16 stream as-is; an adapter on the
    # experts is fine there. Only a quantized engine is refused.
    if _quant_method(hf_config) not in ('fp8', 'mxfp4') and expert_dtype not in ('fp4', 'fp8'):
        return
    if _targets_routed_experts(getattr(tuner_config, 'target_modules', None)):
        raise NotImplementedError(
            'LoRA on DeepSeek-V4 routed experts cannot be synchronized into a quantized rollout engine: a '
            'merged delta is far below the MXFP4 grid step, so re-packing replaces the update with '
            'quantization noise and the rollout silently stays on the unmodified experts. Restrict the '
            'adapter to the attention projections, e.g. '
            'target_modules=[linear_q_down_proj, linear_q_up_proj, linear_kv_proj, linear_proj].')


__all__ = ['check_quantized_weight_sync']

# Copyright (c) ModelScope Contributors. All rights reserved.
# reference from https://github.com/volcengine/verl/blob/main/verl/utils/vllm/patch.py

# Register each MoE model separately so an unsupported vLLM version only skips that model.
import importlib
import logging
from collections.abc import Iterable

from .base import Patch

logger = logging.getLogger(__name__)

SUPPORTED_MOE_MODELS = []


def _register_moe_models(module_path: str, class_names: Iterable[str]) -> None:
    try:
        module = importlib.import_module(module_path)
    except ImportError:
        return
    except Exception as exc:
        logger.warning('Skipping optional MoE model registration from %s: %s', module_path, exc)
        return
    for class_name in class_names:
        cls = getattr(module, class_name, None)
        if cls is not None and cls not in SUPPORTED_MOE_MODELS:
            SUPPORTED_MOE_MODELS.append(cls)


_register_moe_models('vllm.model_executor.models.deepseek_v2', ('DeepseekV2ForCausalLM', 'DeepseekV3ForCausalLM'))
_register_moe_models('vllm.model_executor.models.mixtral', ('MixtralForCausalLM', ))
_register_moe_models('vllm.model_executor.models.qwen2_moe', ('Qwen2MoeForCausalLM', ))
_register_moe_models('vllm.model_executor.models.qwen3_moe', ('Qwen3MoeForCausalLM', ))
_register_moe_models('vllm.model_executor.models.qwen3_vl_moe', ('Qwen3MoeLLMForCausalLM', ))
_register_moe_models('vllm.model_executor.models.qwen3_next', ('Qwen3NextForCausalLM', ))
_register_moe_models('vllm.model_executor.models.kimi_vl', ('KimiVLForConditionalGeneration', ))
_register_moe_models(
    'vllm.models.qwen4_exp.amd.model',
    (
        'Qwen4ExpForCausalLM',
        'Qwen4ExpForConditionalGeneration',
        'Qwen4MoeForCausalLM',
        'Qwen4MoeForConditionalGeneration',
    ),
)
_register_moe_models(
    'vllm.models.qwen4_exp.nvidia.model',
    (
        'Qwen4ExpForCausalLM',
        'Qwen4ExpForConditionalGeneration',
        'Qwen4MoeForCausalLM',
        'Qwen4MoeForConditionalGeneration',
    ),
)
_register_moe_models(
    'vllm_ascend.models.qwen4_exp.model',
    (
        'AscendQwen4ExpForCausalLM',
        'AscendQwen4ExpForConditionalGeneration',
        'AscendQwen4MoeForCausalLM',
        'AscendQwen4MoeForConditionalGeneration',
    ),
)


def _resolve_moe_weight_owner(experts):
    """Unwrap LoRA / MoERunner wrappers to find the module owning ``weight_loader``."""
    seen: set[int] = set()
    cur = experts
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        loader = getattr(cur, 'weight_loader', None)
        if callable(loader):
            return cur
        next_mod = getattr(cur, 'base_layer', None)
        if next_mod is None:
            next_mod = getattr(cur, 'routed_experts', None)
        cur = next_mod
    return None


def patch_qwen35_moe_is_3d_moe_weight_false() -> None:
    # expected_lora_modules : up_proj -> experts.0.up_proj
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

        Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = False
    except ImportError:
        pass
    except Exception as exc:
        logger.warning('Skipping Qwen3.5 MoE is_3d_moe_weight patch due to backend init error: %s', exc)


class VLLMMoEWeights(Patch):

    def __call__(self, model, **kwargs):
        # Work around vllm 0.8.2 fused-MoE weights lacking a weight_loader:
        # assign the experts' weight_loader to the w13/w2 params below.

        # Early return if no MOE models are supported
        if not SUPPORTED_MOE_MODELS:
            return

        original_model_type = type(model)
        if hasattr(model, 'runnable') and 'ACLGraphWrapper' in str(original_model_type):
            model = model.runnable
            original_model_type = type(model)

        # Define MLP attribute mapping for different model types
        MLP_ATTR_MAPPING = {}
        try:
            from vllm.model_executor.models.mixtral import MixtralForCausalLM

            MLP_ATTR_MAPPING[MixtralForCausalLM] = 'block_sparse_moe'
        except Exception:
            pass

        DEFAULT_MLP_ATTR = 'mlp'

        # Resolve the inner model without raising: non-MoE/pooling models expose neither attribute
        # and this patch must stay a no-op for them.
        inner_model = getattr(model, 'model', None) or getattr(model, 'language_model', None)

        if not isinstance(model, tuple(SUPPORTED_MOE_MODELS)) and not isinstance(inner_model,
                                                                                 tuple(SUPPORTED_MOE_MODELS)):
            return

        # Only a confirmed fused-MoE model is required to expose an inner stack to walk; reaching here
        # with inner_model None means a supported MoE type arrived malformed, which is a real error.
        if inner_model is None:
            raise ValueError("The provided model does not have a valid 'model' or 'language_model' attribute.")

        # Multimodal wrappers (Qwen3-VL, Qwen4ExpForConditionalGeneration, etc.) nest the
        # text backbone under ``language_model.model.layers``.
        if not hasattr(inner_model, 'layers') and hasattr(inner_model, 'model'):
            inner_model = inner_model.model

        for layer in inner_model.layers:
            mlp_attr = MLP_ATTR_MAPPING.get(original_model_type, DEFAULT_MLP_ATTR)

            mlp = getattr(layer, mlp_attr, None)
            if not mlp:
                continue

            experts = _resolve_moe_weight_owner(getattr(mlp, 'experts', None))
            if experts is None:
                continue

            # Patch missing weight loaders without clobbering native per-parameter loaders.
            for name, param in mlp.named_parameters():
                is_moe_weight = 'w13_weight' in name or 'w2_weight' in name
                if is_moe_weight and not callable(getattr(param, 'weight_loader', None)):
                    param.weight_loader = experts.weight_loader

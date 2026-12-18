# Copyright (c) ModelScope Contributors. All rights reserved.
# reference from https://github.com/volcengine/verl/blob/main/verl/utils/vllm/patch.py

# Register each MoE model separately so an unsupported vLLM version only skips that model.
from importlib import import_module

from twinkle.utils import get_logger
from .base import Patch

logger = get_logger()

SUPPORTED_MOE_MODELS = []


def _register_moe_models(module_name: str, class_names: tuple[str, ...]) -> None:
    try:
        module = import_module(module_name)
    except ImportError:
        return
    except Exception as exc:
        logger.warning(
            'Skipping MoE model registration for %s due to %s: %s',
            module_name,
            type(exc).__name__,
            exc,
        )
        return
    for class_name in class_names:
        model_cls = getattr(module, class_name, None)
        if model_cls is not None and model_cls not in SUPPORTED_MOE_MODELS:
            SUPPORTED_MOE_MODELS.append(model_cls)


try:
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM, DeepseekV3ForCausalLM

    SUPPORTED_MOE_MODELS.append(DeepseekV2ForCausalLM)
    SUPPORTED_MOE_MODELS.append(DeepseekV3ForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.mixtral import MixtralForCausalLM

    SUPPORTED_MOE_MODELS.append(MixtralForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeForCausalLM

    SUPPORTED_MOE_MODELS.append(Qwen2MoeForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

    SUPPORTED_MOE_MODELS.append(Qwen3MoeForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.qwen3_vl_moe import Qwen3MoeLLMForCausalLM

    SUPPORTED_MOE_MODELS.append(Qwen3MoeLLMForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.qwen3_next import Qwen3NextForCausalLM

    SUPPORTED_MOE_MODELS.append(Qwen3NextForCausalLM)
except ImportError:
    pass

try:
    from vllm.model_executor.models.kimi_vl import KimiVLForConditionalGeneration

    SUPPORTED_MOE_MODELS.append(KimiVLForConditionalGeneration)
except ImportError:
    pass

_register_moe_models('vllm.model_executor.models.deepseek_v4',
                     ('DeepseekV4ForCausalLM', 'DeepseekV4ForConditionalGeneration'))
_register_moe_models('vllm.model_executor.models.deepseek_v41', ('DeepseekV41ForCausalLM', 'DeepseekV41LLMForCausalLM'))
_register_moe_models('vllm.models.deepseek_v4', ('DeepseekV4ForCausalLM', 'DeepseekV4ForConditionalGeneration'))
_register_moe_models('vllm.models.deepseek_v41', ('DeepseekV41ForCausalLM', 'DeepseekV41LLMForCausalLM'))
_register_moe_models('vllm_ascend.models.deepseek_v4', ('AscendDeepseekV4ForCausalLM', ))
_register_moe_models('vllm_ascend.models.deepseek_v4.model', ('AscendDeepseekV4ForCausalLM', ))
_register_moe_models('vllm_ascend.models.deepseek_v4.vl_model', ('AscendDeepseekV4ForConditionalGeneration', ))
_register_moe_models('vllm_ascend.models.deepseek_v41.model', ('AscendDeepseekV41LLMForCausalLM', ))
_register_moe_models('vllm_ascend.models.deepseek_v41.vl_model', ('AscendDeepseekV41ForCausalLM', ))


def _resolve_moe_weight_owner(experts):
    """Unwrap LoRA and MoERunner layers to the module owning expert weights and ``weight_loader``.

    Supported vLLM / vLLM-Ascend MoE layer hierarchies:
    - vLLM <=0.23 ``FusedMoE``: ``experts.weight_loader`` directly on ``mlp.experts``.
    - vLLM <=0.23 with LoRA: ``FusedMoEWithLoRA`` / ``AscendFusedMoEWithLoRA`` -> ``base_layer`` (``FusedMoE``).
    - vLLM 0.32+ / 0.34 ``MoERunner`` / ``AscendMoERunner`` (created by ``FusedMoEFactory``):
      ``experts.routed_experts`` (``RoutedExperts``) owns ``w13_weight``, ``w2_weight``, and ``weight_loader``.
    - vLLM 0.32+ / 0.34 with LoRA: ``FusedMoEWithLoRA`` / ``AscendFusedMoEWithLoRA`` /
      ``AscendFusedMoE3DWithLoRA`` -> ``base_layer`` (``MoERunner``) -> ``routed_experts`` (``RoutedExperts``).
    """
    current = experts
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if callable(getattr(current, 'weight_loader', None)):
            return current
        next_owner = None
        for attr in ('base_layer', 'routed_experts', 'runner'):
            candidate = getattr(current, attr, None)
            if candidate is not None and id(candidate) not in seen:
                next_owner = candidate
                break
        current = next_owner
    return None


def patch_qwen35_moe_is_3d_moe_weight_false() -> None:
    # expected_lora_modules : up_proj -> experts.0.up_proj
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

        Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = False
    except ImportError:
        pass
    except Exception as exc:
        logger.warning(
            'Skipping Qwen3.5 MoE 3D-weight patch due to %s: %s',
            type(exc).__name__,
            exc,
        )


class VLLMMoEWeights(Patch):
    """Ensure fused MoE ``w13_weight`` / ``w2_weight`` parameters carry an expert ``weight_loader``.

    Supports both legacy ``FusedMoE`` (vLLM <=0.23) and ``MoERunner`` -> ``RoutedExperts``
    (vLLM 0.32+/0.34, including ``FusedMoEWithLoRA`` / ``AscendFusedMoEWithLoRA`` wrappers).
    Existing callable ``param.weight_loader`` attributes attached natively during parameter
    creation (e.g. ``RoutedExperts.create_weights`` via ``set_weight_attrs``) are preserved.
    """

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
        except ImportError:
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

        if (not hasattr(inner_model, 'layers') and hasattr(inner_model, 'model')
                and hasattr(inner_model.model, 'layers')):
            inner_model = inner_model.model

        for _layer_idx, layer in enumerate(inner_model.layers):
            mlp_attr = MLP_ATTR_MAPPING.get(original_model_type, DEFAULT_MLP_ATTR)

            mlp = getattr(layer, mlp_attr, None)
            if not mlp:
                continue

            experts = getattr(mlp, 'experts', None)
            weight_owner = _resolve_moe_weight_owner(experts)
            if weight_owner is None:
                continue

            weight_loader = weight_owner.weight_loader
            named_params = (
                weight_owner.named_parameters()
                if hasattr(weight_owner, 'named_parameters') else mlp.named_parameters())
            # Attach the resolved expert weight_loader only when missing so native
            # per-parameter loaders (e.g. RoutedExperts / quantized schemes) are never clobbered.
            for name, param in named_params:
                if ('w13_weight' in name
                        or 'w2_weight' in name) and not callable(getattr(param, 'weight_loader', None)):
                    param.weight_loader = weight_loader

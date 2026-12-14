# Copyright (c) ModelScope Contributors. All rights reserved.
# reference from https://github.com/volcengine/verl/blob/main/verl/utils/vllm/patch.py

# Register each MoE model separately so an unsupported vLLM version only skips that model.
import re

from .base import Patch

SUPPORTED_MOE_MODELS = []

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


def patch_qwen35_moe_is_3d_moe_weight_false() -> None:
    # expected_lora_modules : up_proj -> experts.0.up_proj
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

        Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = False
    except ImportError:
        pass


def wrapped_expert_weight_name(model, name: str) -> str:
    """Use the expert runner's module names when bypassing the V4 top-level checkpoint loader."""
    if getattr(getattr(model, 'config', None), 'model_type', None) == 'deepseek_v4':
        match = re.fullmatch(r'(?:model\.)?(layers\.\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.(\w+)\.weight', name)
        if match:
            layer, expert, projection = match.groups()
            projection = {'w1': 'gate_proj', 'w2': 'down_proj', 'w3': 'up_proj'}.get(projection, projection)
            return f'model.{layer}.mlp.experts.{expert}.{projection}.weight'
    return name


def _bind_dsv4_attention_adapters(model):
    """DSA stores projection references before vLLM installs its LoRA wrappers."""
    for name, attention in model.named_modules():
        if not name.endswith('.self_attn'):
            continue
        dsa = getattr(attention, 'dsa_attn', None)
        impl = getattr(getattr(dsa, 'dsa_attn', dsa), 'impl', None)
        if impl is None:
            continue
        for leaf in ('wq_a', 'wq_b', 'wkv', 'wo_b'):
            wrapped = getattr(attention, leaf, None)
            original = getattr(wrapped, 'base_layer', None)
            if original is None:
                continue
            if getattr(impl, leaf, None) is original:
                setattr(impl, leaf, wrapped)
            cv = getattr(impl, f'cv_{leaf}', None)
            if cv is not None and getattr(cv, 'linear', None) is original:
                cv.linear = wrapped
                # CVLinearWrapper uses this branch to pass x through quantize() and call
                # linear.forward() in matmul(). Its split path bypasses LoRA via quant_method.
                cv._has_communication = True


class VLLMMoEWeights(Patch):

    def __call__(self, model, **kwargs):
        if getattr(getattr(model, 'config', None), 'model_type', None) == 'deepseek_v4':
            _bind_dsv4_attention_adapters(model)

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

        # TODO(@leisuzz): class Qwen3MoeLLMForCausalLM is not available if VLLM version < 0.11.0,
        # will update the 'if statement' with 'isinstance' when verl commonly use VLLM version >= 0.11.0
        if type(inner_model).__name__ == 'Qwen3MoeLLMForCausalLM':
            inner_model = inner_model.model  # Reassign inner_model in Qwen3-vl

        for layer_idx, layer in enumerate(inner_model.layers):
            mlp_attr = MLP_ATTR_MAPPING.get(original_model_type, DEFAULT_MLP_ATTR)

            mlp = getattr(layer, mlp_attr, None)
            if not mlp:
                continue

            experts = getattr(mlp, 'experts', None)
            if not experts or not hasattr(experts, 'weight_loader'):
                continue

            # Patch the weight loaders
            for name, param in mlp.named_parameters():
                if 'w13_weight' in name or 'w2_weight' in name:
                    param.weight_loader = experts.weight_loader

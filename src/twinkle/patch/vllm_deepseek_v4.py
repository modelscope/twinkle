# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import Patch


class VLLMDeepSeekV4Patch(Patch):
    """Bind Ascend DSA projections to the LoRA wrappers installed by vLLM."""

    def __call__(self, model, **kwargs):
        if getattr(getattr(model, 'config', None), 'model_type', None) == 'deepseek_v4':
            self._bind_attention_adapters(model)

    @staticmethod
    def _bind_attention_adapters(model):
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

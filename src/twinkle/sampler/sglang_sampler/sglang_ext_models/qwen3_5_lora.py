# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen3.5 GatedDeltaNet ``in_proj_ba`` LoRA support for sglang, loaded via SGLANG_EXTERNAL_MODEL_PACKAGE
in every model-resolving process (including TP workers); activated only when an adapter targets ``in_proj_ba``.

sglang 0.5.x fuses ``in_proj_b`` + ``in_proj_a`` into one module its LoRA system does not know:
``get_hidden_dim`` raises NotImplementedError, ``get_stacked_multiply`` defaults to 1, and it is
absent from the attention-TP LoRA name set."""
from sglang.srt.lora import mem_pool as _mem_pool
from sglang.srt.lora.utils import get_stacked_multiply as _default_stacked_multiply
from sglang.srt.models.qwen3_5 import (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5MoeForCausalLM,
                                       Qwen3_5MoeForConditionalGeneration)

# in_proj_ba is built on the attention-TP group like the other GDN input projection.
_mem_pool.ATTN_TP_LORA_MODULE_NAMES = frozenset(set(_mem_pool.ATTN_TP_LORA_MODULE_NAMES) | {'in_proj_ba'})


def _ba_hidden_dim(config):
    cfg = config.get_text_config() if hasattr(config, 'get_text_config') else config
    return cfg.hidden_size, int(cfg.linear_num_value_heads) * 2


class _BaLoraMixin:
    """Teach the LoRA memory pool the fused in_proj_ba geometry (2 stacked slices b/a)."""

    def get_stacked_multiply(self, module_name: str) -> int:
        if module_name == 'in_proj_ba':
            return 2
        return _default_stacked_multiply(module_name, None)


class TwinkleQwen3_5ForCausalLM(_BaLoraMixin, Qwen3_5ForCausalLM):

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if module_name == 'in_proj_ba':
            return _ba_hidden_dim(self.config)
        return super().get_hidden_dim(module_name, layer_idx)


class TwinkleQwen3_5MoeForCausalLM(_BaLoraMixin, Qwen3_5MoeForCausalLM):

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if module_name == 'in_proj_ba':
            return _ba_hidden_dim(self.config)
        return super().get_hidden_dim(module_name, layer_idx)


class TwinkleQwen3_5ForConditionalGeneration(_BaLoraMixin, Qwen3_5ForConditionalGeneration):

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if module_name == 'in_proj_ba':
            return _ba_hidden_dim(self.config)
        return super().get_hidden_dim(module_name, layer_idx)


class TwinkleQwen3_5MoeForConditionalGeneration(_BaLoraMixin, Qwen3_5MoeForConditionalGeneration):

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if module_name == 'in_proj_ba':
            return _ba_hidden_dim(self.config)
        return super().get_hidden_dim(module_name, layer_idx)


# Register under the STOCK architecture names (``__name__`` is the registry key) so sglang's
# resolve_model_cls fast-path returns these subclasses; other archs use the default-model fallback.
TwinkleQwen3_5ForCausalLM.__name__ = 'Qwen3_5ForCausalLM'
TwinkleQwen3_5MoeForCausalLM.__name__ = 'Qwen3_5MoeForCausalLM'
TwinkleQwen3_5ForConditionalGeneration.__name__ = 'Qwen3_5ForConditionalGeneration'
TwinkleQwen3_5MoeForConditionalGeneration.__name__ = 'Qwen3_5MoeForConditionalGeneration'

EntryClass = [
    TwinkleQwen3_5ForCausalLM,
    TwinkleQwen3_5MoeForCausalLM,
    TwinkleQwen3_5ForConditionalGeneration,
    TwinkleQwen3_5MoeForConditionalGeneration,
]

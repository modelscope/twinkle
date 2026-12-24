# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen3.5 / Qwen4 LoRA geometry for sglang, loaded via SGLANG_EXTERNAL_MODEL_PACKAGE
in every model-resolving process (including TP workers); activated by the sampler whenever LoRA is on.

sglang 0.5.x fuses ``in_proj_b`` + ``in_proj_a`` into one module its LoRA system does not know:
``get_hidden_dim`` raises NotImplementedError, ``get_stacked_multiply`` defaults to 1, and it is
absent from the attention-TP LoRA name set."""
from sglang.srt.lora import lora_manager as _lora_manager
from sglang.srt.lora import mem_pool as _mem_pool
from sglang.srt.lora import utils as _lora_utils
from sglang.srt.lora.utils import get_stacked_multiply as _default_stacked_multiply
from sglang.srt.models.qwen3_5 import (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5MoeForCausalLM,
                                       Qwen3_5MoeForConditionalGeneration)
try:
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
except ImportError:
    # An sglang build without Qwen4 must still serve the Qwen3.5 GDN adapters this package exists for.
    Qwen4ExpForConditionalGeneration = None

# in_proj_ba is built on the attention-TP group like the other GDN input projection.
_mem_pool.ATTN_TP_LORA_MODULE_NAMES = frozenset(set(_mem_pool.ATTN_TP_LORA_MODULE_NAMES) | {'in_proj_ba'})

# The memory pool resolves `--lora-target-modules all` against a known-module vocabulary that predates the
# fused projection, so a synced adapter carrying in_proj_ba is rejected as incompatible with the pool.
# Builds without that vocabulary never reject in_proj_ba, so there is nothing to extend.
_known_target_modules = getattr(_lora_utils, '_KNOWN_LORA_TARGET_MODULES', None)
if _known_target_modules is not None:
    _lora_utils._KNOWN_LORA_TARGET_MODULES = frozenset(set(_known_target_modules) | {'in_proj_ba'})

_auto_detect_target_modules = getattr(_lora_utils, 'auto_detect_lora_target_modules', None)

if _auto_detect_target_modules is not None:

    def _auto_detect_with_in_proj_ba(model):
        names = _auto_detect_target_modules(model)
        if any(name.split('.')[-1] == 'in_proj_ba' for name, _ in model.named_modules()):
            names.add('in_proj_ba')
        return names

    _lora_utils.auto_detect_lora_target_modules = _auto_detect_with_in_proj_ba
    if hasattr(_lora_manager, 'auto_detect_lora_target_modules'):
        _lora_manager.auto_detect_lora_target_modules = _auto_detect_with_in_proj_ba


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

if Qwen4ExpForConditionalGeneration is not None:

    class TwinkleQwen4ExpForConditionalGeneration(_BaLoraMixin, Qwen4ExpForConditionalGeneration):
        """Qwen4's outer class carries no ``get_hidden_dim``, so sglang falls back to a dim table that
        rejects every GDN module; the inner text model already knows them."""

        def get_hidden_dim(self, module_name: str, layer_idx: int):
            if module_name == 'in_proj_ba':
                return _ba_hidden_dim(self.config)
            return self.model.get_hidden_dim(module_name, layer_idx)

    TwinkleQwen4ExpForConditionalGeneration.__name__ = 'Qwen4ExpForConditionalGeneration'
    EntryClass.append(TwinkleQwen4ExpForConditionalGeneration)

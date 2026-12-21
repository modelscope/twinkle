# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-specific compatibility hooks for building a vLLM ``VllmConfig``."""
from __future__ import annotations

from typing import Any

_DEEPSEEK_V41_TYPES = frozenset({'deepseek_v41', 'deepseek_v41_text'})


def apply_pre_engine_config_patches() -> None:
    """Install model patches that must precede ``VllmConfig`` model validation."""
    from twinkle.patch.vllm_lora_weights import _enable_deepseek_v41_vl_lora

    _enable_deepseek_v41_vl_lora()


def normalize_engine_hf_config(vllm_config: Any) -> None:
    """Fill optional DeepSeek-V4.1 fields the vLLM model entry assumes non-empty."""
    hf_cfg = getattr(getattr(vllm_config, 'model_config', None), 'hf_config', None)
    if hf_cfg is None:
        return
    text_cfg = getattr(hf_cfg, 'text_config', hf_cfg)
    model_types = {getattr(text_cfg, 'model_type', None), getattr(hf_cfg, 'model_type', None)}
    if not model_types & _DEEPSEEK_V41_TYPES:
        return
    # The V4.1 entry checks ``candidate_source_layer_id >= 0``; disabled is written as None.
    if getattr(text_cfg, 'candidate_source_layer_id', 0) is None:
        text_cfg.candidate_source_layer_id = -1
    # An all-sliding-window checkpoint has no DSA source layers, while the entry still calls
    # max() on the lists: point them at a past-the-end layer so no compressor/indexer is built.
    num_layers = int(getattr(text_cfg, 'num_hidden_layers', 0))
    if num_layers and not getattr(text_cfg, 'kv_source_layer_ids', None):
        text_cfg.kv_source_layer_ids = [num_layers]
    if num_layers and not getattr(text_cfg, 'index_source_layer_ids', None):
        text_cfg.index_source_layer_ids = [num_layers]

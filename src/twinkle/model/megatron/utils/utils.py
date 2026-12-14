# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations


def _find_layers(model, cond_fn):
    """Every full mcore module path under ``model`` satisfying ``cond_fn(name, module)``."""
    return [name for name, module in model.named_modules() if cond_fn(name, module)]


def _find_embedding(model):
    """mcore's embedding modules, used to expand the ``'all-embedding'`` keyword."""
    from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
    return _find_layers(model, lambda name, module: isinstance(module, LanguageModelEmbedding) and 'lora' not in name)


def prepare_packed_model_kwargs(model_kwargs):
    """Remove the dense attention mask when mcore receives packed sequence parameters."""
    if model_kwargs.get('packed_seq_params') is not None and model_kwargs.get('attention_mask') is not None:
        model_kwargs = dict(model_kwargs)
        model_kwargs['attention_mask'] = None
    return model_kwargs

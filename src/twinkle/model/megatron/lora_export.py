# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import inspect
import torch
from typing import Any, Iterable, List, Optional

from twinkle.utils import get_logger

logger = get_logger()


def clear_frozen_quant_stash(models: Iterable[Any]) -> None:
    """Drop the bf16 init copy TE keeps on fp8/fp4 params that end up frozen."""
    released = 0
    seen = set()
    for model in models:
        for param in model.parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            if param.requires_grad:
                continue
            stash = getattr(param, '_high_precision_init_val', None)
            if stash is None or not hasattr(param, 'clear_high_precision_init_val'):
                continue
            released += stash.numel() * stash.element_size()
            param.clear_high_precision_init_val()
    if released:
        logger.info('Released %.1f GiB of frozen quant param init copies', released / 2**30)


def prune_frozen_sharded_entries(value: Any) -> Any:
    """Drop sharded entries backed by frozen parameters from a model sharded state dict."""
    from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory  # lazy: optional megatron

    if isinstance(value, dict):
        pruned = {}
        for key, child in value.items():
            kept = prune_frozen_sharded_entries(child)
            if kept is not None:
                pruned[key] = kept
        return pruned if pruned else None
    if isinstance(value, list):
        pruned = [kept for child in value if (kept := prune_frozen_sharded_entries(child)) is not None]
        return pruned if pruned else None
    if isinstance(value, (ShardedTensor, ShardedTensorFactory)):
        data = getattr(value, 'data', None)
        if isinstance(data, torch.Tensor) and not data.requires_grad:
            return None
    return value


def merged_lora_target_modules(optimizer_group: Any, default_group: Any) -> Optional[List[str]]:
    """Plain leaf module names an active LoRA adapter targets, or None for unfiltered export."""
    try:
        optimizer_config = optimizer_group.get(default_group)
        targets = getattr(getattr(optimizer_config, 'adapter_config', None), 'target_modules', None)
    except Exception:
        return None
    if not isinstance(targets, (list, tuple, set)) or not targets:
        return None
    names = sorted({str(name).rsplit('.', 1)[-1] for name in targets})
    if not all(name and name.replace('_', '').isalnum() and name[0] != '0' for name in names):
        return None
    return names


def hf_export_kwargs(bridge_export: Any, optimizer_group: Any, default_group: Any,
                     only_adapted_modules: bool, *, model: Any = None,
                     allow_skip_unsupported: bool = False) -> dict:
    """Optional export filters supported by the bridge, for adapter-only or partial refits."""
    kwargs = {}
    params = inspect.signature(bridge_export).parameters
    if allow_skip_unsupported and 'skip_unsupported_export' in params:
        kwargs['skip_unsupported_export'] = True
    if only_adapted_modules and 'include_module_names' in params:
        targets = merged_lora_target_modules(optimizer_group, default_group)
        if targets:
            if model is not None:
                models = model if isinstance(model, (list, tuple)) else [model]
                available = {
                    name.rsplit('.', 1)[-1]
                    for item in models
                    for name, _ in item.named_modules()
                    if name
                }
                missing = sorted(set(targets) - available)
                if missing:
                    raise ValueError(f'LoRA target modules {missing} do not match any model leaf module; '
                                     'cannot filter the merged export.')
            kwargs['include_module_names'] = targets
            logger.info('Merged LoRA sync exports only adapter target modules: %s', targets)
    return kwargs

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import json
import os
import torch
from contextlib import contextmanager
from peft import PeftModel
from safetensors import safe_open
from typing import Any, Callable, Dict, Iterable, List, Mapping

LORA_STATE_KEY_MARKERS = ('lora_A', 'lora_B', 'lora_embedding', 'lora_magnitude_vector')
#: PEFT wraps a fully-trained module copy as ``<parent>.modules_to_save.<adapter>.<module>``.
MODULES_TO_SAVE_SEGMENT = '.modules_to_save.'
#: trainable_tokens keeps its delta in a ParameterDict, so the adapter segment is the LAST
#: component (``<parent>.trainable_tokens_delta.<adapter>``) rather than an infix.
TRAINABLE_TOKENS_SEGMENT = '.trainable_tokens_delta'
#: The two trainable_tokens bookkeeping buffers that ride next to the delta (per adapter).
TRAINABLE_TOKENS_BUFFER_SEGMENTS = ('.token_indices.', '.trainable_tokens_original.')


def is_lora_state_key(name: str) -> bool:
    return any(marker in name for marker in LORA_STATE_KEY_MARKERS)


def is_trainable_tokens_key(name: str) -> bool:
    """The trainable_tokens delta or one of its bookkeeping buffers.

    Adapter-side entries with no bare-model counterpart: a reader folds them into
    ``*.base_layer.weight`` (base weight with the ``token_indices`` rows replaced by the delta).
    """
    return TRAINABLE_TOKENS_SEGMENT in name or any(segment in name for segment in TRAINABLE_TOKENS_BUFFER_SEGMENTS)


def is_saveable_adapter_key(name: str) -> bool:
    """LoRA deltas, the full trainable copies under ``modules_to_save``, and trainable_tokens deltas."""
    return (is_lora_state_key(name) or MODULES_TO_SAVE_SEGMENT in name or TRAINABLE_TOKENS_SEGMENT in name)


def key_belongs_to_adapter(name: str, adapter_name: str) -> bool:
    """Whether a saveable adapter key belongs to ``adapter_name``.

    Handles the lora_X / modules_to_save infix shapes and the trainable_tokens_delta suffix
    shape (adapter name as the LAST component, no trailing dot). Every adapter save path must
    use this predicate; an infix-only test silently drops the suffix shape.
    """
    if not is_saveable_adapter_key(name):
        return False
    adapter_segment = f'.{adapter_name}'
    return f'{adapter_segment}.' in name or name.endswith(adapter_segment)


def collect_local_state(module: torch.nn.Module, *, include_buffers: bool = False) -> dict[str, torch.Tensor]:
    """Return the module's parameters (and optionally persistent buffers) by qualified name.

    Values are the live tensors; converting to a gathered/cpu copy stays with the caller.
    """
    state: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        state[name] = param
    if include_buffers:
        from .host_embedding import HostEmbedding

        for module_name, submodule in module.named_modules():
            if isinstance(submodule, HostEmbedding):
                key = f'{module_name}.weight' if module_name else 'weight'
                state[key] = submodule.weight
            for buffer_name, buffer in submodule.named_buffers(recurse=False):
                if buffer_name in submodule._non_persistent_buffers_set:
                    continue
                key = f'{module_name}.{buffer_name}' if module_name else buffer_name
                state[key] = buffer
    return state


def normalize_adapter_keys(state: dict[str, Any], adapter_name: str) -> dict[str, Any]:
    """Strip the PEFT wrapper segments adapter checkpoints store their keys without.

    ``...modules_to_save.<adapter>.x`` collapses to ``...x``; other ``...<adapter>.x`` keys
    collapse their adapter segment likewise.
    """
    modules_to_save_infix = f'{MODULES_TO_SAVE_SEGMENT}{adapter_name}.'
    adapter_suffix = f'.{adapter_name}.'
    adapter_tail = f'.{adapter_name}'
    processed = {}
    for key, value in state.items():
        if modules_to_save_infix in key:
            normalized = key.replace(modules_to_save_infix, '.')
        elif key.endswith(adapter_tail):
            normalized = key[:-len(adapter_tail)]
        else:
            normalized = key.replace(adapter_suffix, '.')
        processed[normalized] = value
    return processed


def _remap_names(values, name_mapping: Mapping[str, str]):
    """Remap parameter names while preserving numeric parameter IDs."""
    return [name_mapping.get(value, value) if isinstance(value, str) else value for value in values]


@contextmanager
def merged_lora_adapters(models: Iterable):
    """Merge every PEFT adapter in ``models`` for the duration of the block, then unmerge.

    Merge/unmerge runs in the base weight's dtype (typically bf16), so the restored base weights
    can differ by a few ulps from their pre-merge values; callers needing a bit-exact base must
    snapshot it explicitly.
    """
    peft_models: list[PeftModel] = [model for model in models if isinstance(model, PeftModel)]
    try:
        for model in peft_models:
            model.merge_adapter()
        yield
    finally:
        for model in peft_models:
            model.unmerge_adapter()


def remap_optimizer_state_names(state_dict: dict[str, Any], name_mapping: Mapping[str, str]) -> None:
    """Remap parameter identifiers in an optimizer state dict in place."""
    if not name_mapping:
        return

    state = state_dict.get('state')
    if isinstance(state, dict):
        state_dict['state'] = {
            name_mapping.get(name, name) if isinstance(name, str) else name: value
            for name, value in state.items()
        }

    for group in state_dict.get('param_groups', []):
        for field in ('params', 'param_names'):
            values = group.get(field)
            if isinstance(values, (list, tuple)):
                group[field] = _remap_names(values, name_mapping)


def transform_optimizer_state_tensors(state_dict: dict[str, Any], transform: Callable[[str, Any], Any]) -> None:
    """Reshape every per-parameter state entry of ``state_dict`` through ``transform(name, tensor)``.

    Entries are addressed by checkpoint name (torch keys ``state`` by position with names in
    ``param_names``; the DCP helpers key by name). Scalars (Adam's ``step``) are left alone.

    Copy-on-write: ``Optimizer.state_dict()`` reuses the LIVE per-parameter inner dicts by
    reference, so each changed entry is replaced with a shallow copy, never mutated in place
    (that would corrupt the running optimizer's moments). Unchanged entries keep their identity.
    """
    state = state_dict.get('state')
    if not isinstance(state, dict):
        return

    for group in state_dict.get('param_groups', []):
        names = group.get('param_names') or []
        for index, key in enumerate(group.get('params', [])):
            name = key if isinstance(key, str) else (names[index] if index < len(names) else None)
            entry = state.get(key)
            if name is None or not isinstance(entry, dict):
                continue
            replacement = None
            for field, value in entry.items():
                if hasattr(value, 'ndim') and value.ndim >= 2:
                    transformed = transform(name, value)
                    if transformed is not value:
                        if replacement is None:
                            replacement = dict(entry)
                        replacement[field] = transformed
            if replacement is not None:
                state[key] = replacement


def with_tied_weight_aliases(model, state_dict: dict) -> dict:
    """Expand omitted checkpoint names only for parameters shared by identity."""
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    expanded = dict(state_dict)
    for names in aliases.values():
        if len(names) < 2:
            continue
        source = next((name for name in names if name in state_dict), None)
        if source is not None:
            for name in names:
                expanded.setdefault(name, state_dict[source])
    return expanded


def convert_checkpoint_keys_to_runtime(model, state_dict: dict) -> dict:
    """Map raw HF checkpoint keys onto the live model's runtime parameter names.

    transformers>=5 ``save_pretrained`` writes the *original* key format while the runtime tree
    uses converted names, so a raw safetensors resume must replay the model's weight conversions
    (``_weight_conversions``, falling back to the registered mapping) like ``from_pretrained``
    does. Models without conversions (or too-old transformers) return the dict unchanged.
    """
    if hasattr(model, 'get_base_model'):
        model = model.get_base_model()
    # The conversion path reads model.config below; only an HF model carries one. transformers
    # returns generic renamings (LayerNorm.gamma->weight, ...) for ANY module, so `not conversions`
    # cannot gate this -- a non-HF module (e.g. a bare nn.Linear) must return unchanged, not crash.
    if getattr(model, 'config', None) is None:
        return state_dict
    try:
        from transformers.core_model_loading import WeightConverter, WeightRenaming, dot_natural_key, rename_source_key
    except ImportError:
        return state_dict
    conversions = getattr(model, '_weight_conversions', None)
    if conversions is None:
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            conversions = get_model_conversion_mapping(model)
        except Exception:
            return state_dict
    if not conversions:
        return state_dict
    renamings = [c for c in conversions if isinstance(c, WeightRenaming)]
    converters = [c for c in conversions if isinstance(c, WeightConverter)]
    if not renamings and not converters:
        return state_dict
    runtime_keys = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
    meta = dict.fromkeys(runtime_keys, True)  # membership only, for base_model_prefix decisions
    base_prefix = getattr(model, 'base_model_prefix', None)
    pattern_to_converter = {k: c for c in converters for k in c.source_patterns}
    collected: dict[str, Any] = {}
    expanded: dict[str, Any] = {}
    for key in sorted(state_dict, key=dot_natural_key):
        tensor = state_dict[key]
        renamed, source_pattern = rename_source_key(key, renamings, converters, base_prefix, meta)
        if renamed not in runtime_keys and key in runtime_keys:
            # Already-runtime key: do not rename, only fix a possible base_model_prefix.
            renamed, source_pattern = rename_source_key(
                key, [], [], base_model_prefix=base_prefix, meta_state_dict=meta)
        if renamed not in runtime_keys:
            # Keep unmatched keys as-is so the downstream strict load reports them.
            expanded[renamed] = tensor
            continue
        if source_pattern is not None:
            transform = collected.setdefault(renamed, copy.deepcopy(pattern_to_converter[source_pattern]))
        else:
            transform = collected.setdefault(renamed, WeightRenaming(key, renamed))
            source_pattern = key
        transform.add_tensor(renamed, key, source_pattern, tensor)
    for name, transform in collected.items():
        realized = transform.convert(name, model=model, config=model.config)
        for target, param in realized.items():
            expanded[target] = param[0] if isinstance(param, list) else param
    return expanded


def checkpoint_weight_keys(output_dir: str) -> set[str] | None:
    """Weight keys written under ``output_dir``; ``None`` when no safetensors file exists."""
    index_path = os.path.join(output_dir, 'model.safetensors.index.json')
    if os.path.isfile(index_path):
        with open(index_path) as f:
            return set(json.load(f)['weight_map'])
    weights_path = os.path.join(output_dir, 'model.safetensors')
    if not os.path.isfile(weights_path):
        return None
    with safe_open(weights_path, framework='pt') as f:
        return set(f.keys())


def _is_prefixed_of(key: str, expected: set[str]) -> bool:
    parts = key.split('.')
    return any('.'.join(parts[i:]) in expected for i in range(1, len(parts)))


def verify_saved_checkpoint_keys(output_dir: str, expected_keys: set[str]) -> set[str] | None:
    """Return saved keys that are an expected key plus an extra prefix.

    ``save_pretrained`` may re-apply the model's load-time renaming, so weights can land on disk
    prefixed while ``config.json`` declares the unwrapped architecture; such a checkpoint is not
    loadable outside twinkle. Keys the collector adds on purpose (e.g. ``HostEmbedding`` tables)
    are part of ``expected_keys`` and are never reported.
    """
    saved = checkpoint_weight_keys(output_dir)
    if saved is None:
        return None
    return {key for key in saved - expected_keys if _is_prefixed_of(key, expected_keys)} or None

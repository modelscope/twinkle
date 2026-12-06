# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint state-dict helpers shared by the transformers strategies and the model layer.

The strategies own *collection* (how sharded tensors reach host memory), this module owns
*key semantics* (which names belong to an adapter, how they normalize for checkpoints, and
how identifiers remap when a checkpoint crosses name conventions):

- ``is_lora_state_key`` / ``is_saveable_adapter_key`` / ``key_belongs_to_adapter`` -- the
  single source of truth for adapter-key filtering. The strategies previously each carried
  a private copy, and the deepspeed copy forgot the ``modules_to_save`` segment, silently
  dropping fully trained modules from adapter checkpoints.
- ``collect_local_state`` -- the single collection primitive. It enumerates parameters and,
  on request, persistent buffers. PEFT ``modules_to_save`` trains a full copy of a module,
  whose persistent buffers (calibration statistics, temperature, ...) must ride along in
  every adapter/full checkpoint; enumerating ``named_parameters()`` alone loses them.
- ``normalize_adapter_keys`` -- strips the PEFT wrapper segments under which checkpoint
  consumers expect the keys.
- ``remap_optimizer_state_names`` -- renames the parameter identifiers inside an optimizer
  state dict (regular optimizers use numeric IDs, full FSDP states use FQNs; only string
  identifiers are remapped, so both formats share this path).
- ``transform_optimizer_state_tensors`` -- hands every per-parameter entry of an optimizer
  state dict to a caller's reshape, for parameters whose live and checkpoint shapes differ.
- ``with_tied_weight_aliases`` -- re-expands the checkpoint names omitted for parameters
  shared by identity (tied weights).
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Mapping

import torch

LORA_STATE_KEY_MARKERS = ('lora_A', 'lora_B', 'lora_embedding')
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

    All three are adapter-side entries with no counterpart on a bare model: the effective weight is
    the base weight with the ``token_indices`` rows replaced by the delta (PEFT's
    ``TrainableTokensLayer.get_merged_weights``), so a reader that needs the bare model's state folds
    them into ``*.base_layer.weight`` and skips these keys.
    """
    return TRAINABLE_TOKENS_SEGMENT in name or any(segment in name for segment in TRAINABLE_TOKENS_BUFFER_SEGMENTS)


def is_saveable_adapter_key(name: str) -> bool:
    """LoRA deltas, the full trainable copies under ``modules_to_save``, and trainable_tokens deltas."""
    return (is_lora_state_key(name) or MODULES_TO_SAVE_SEGMENT in name
            or TRAINABLE_TOKENS_SEGMENT in name)


def key_belongs_to_adapter(name: str, adapter_name: str) -> bool:
    """Whether a saveable adapter key belongs to ``adapter_name``.

    Covers the three PEFT key shapes:

    - ``...lora_X.<adapter>.`` -- adapter name as an infix segment;
    - ``...modules_to_save.<adapter>.`` -- adapter name as an infix segment;
    - ``...trainable_tokens_delta.<adapter>`` -- adapter name as the LAST component
      (no trailing dot), because the delta lives in a ``ParameterDict``.

    Every strategy's adapter save path must use this single predicate; an infix-only
    test silently drops the trainable_tokens suffix shape and saves an empty adapter.
    """
    if not is_saveable_adapter_key(name):
        return False
    adapter_segment = f'.{adapter_name}'
    return f'{adapter_segment}.' in name or name.endswith(adapter_segment)


def collect_local_state(module: torch.nn.Module, *, include_buffers: bool = False) -> Dict[str, torch.Tensor]:
    """Return the module's parameters (and optionally persistent buffers) by qualified name.

    The values are the live tensors on whatever device the strategy keeps them; converting
    to a gathered/cpu copy stays with the caller (sharding details differ per strategy).
    """
    state: Dict[str, torch.Tensor] = {}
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


def normalize_adapter_keys(state: Dict[str, Any], adapter_name: str) -> Dict[str, Any]:
    """Strip the PEFT wrapper segments adapter checkpoints store their keys without.

    ``...modules_to_save.<adapter>.x`` collapses to ``...x`` (the wrapper is transparent
    on load), other ``...<adapter>.x`` keys collapse their adapter segment likewise.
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


def transform_optimizer_state_tensors(state_dict: dict[str, Any],
                                      transform: Callable[[str, Any], Any]) -> None:
    """Reshape every per-parameter state entry of ``state_dict`` through ``transform(name, tensor)``.

    An entry is addressed by its checkpoint name whichever way the optimizer keyed it: torch's
    ``state_dict()`` keys ``state`` by position and carries the names in ``param_names``, the
    DCP helpers key it by name directly. Scalars (Adam's ``step``) are left alone.

    Copy-on-write: ``Optimizer.state_dict()`` builds a fresh outer ``state`` mapping but reuses the
    LIVE per-parameter inner dicts by reference, so writing ``entry[field]`` in place would mutate
    the running optimizer's moments. A multi-LoRA save slices those moments from the slot's ``max_r``
    down to the tenant's ``r``; doing that to the live state leaves ``exp_avg``/``exp_avg_sq`` shaped
    ``(r, ...)`` against ``(max_r, ...)`` parameters, and the next fused/foreach Adam(W) step aborts
    ("params, grads, exp_avgs, and exp_avg_sqs must have same dtype, device, and layout"). We therefore
    replace the entry in the (fresh) outer dict with a shallow copy carrying the transformed tensors,
    never touching the inner dict the optimizer still owns. Entries the transform leaves identical are
    not copied, so non-adapter state keeps its object identity for the DCP/DTensor paths.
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

    transformers>=5 ``save_pretrained`` (``save_original_format=True``, the default the
    full-model save path uses) writes checkpoints in the *original* key format via
    ``revert_weight_conversion`` (e.g. Qwen2.5-VL ``visual.*`` / ``model.layers.*``),
    while the runtime module tree uses the converted names (``model.visual.*`` /
    ``model.language_model.layers.*``). ``from_pretrained`` replays that conversion on
    load; a raw ``safetensors`` read + ``set_model_state_dict`` resume path must do the
    same, or every key of a converted family lands as missing/unexpected. This replays
    the forward transforms the model itself loaded with (``_weight_conversions``),
    falling back to the registered mapping; renaming-only families are handled
    key-by-key and ``WeightConverter`` ops (e.g. MoE expert fusion) go through the
    converter, mirroring transformers' own load loop. Models without conversions (or
    transformers too old to expose the API) return the dict unchanged.
    """
    if hasattr(model, 'get_base_model'):
        model = model.get_base_model()
    try:
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            dot_natural_key,
            rename_source_key,
        )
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

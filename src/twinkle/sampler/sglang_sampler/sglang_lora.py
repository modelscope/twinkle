# Copyright (c) ModelScope Contributors. All rights reserved.
"""Normalize a PEFT LoRA adapter into the layout sglang's LoRA engine can serve, without touching the
user's checkpoint or dropping any trained delta: regex ``target_modules`` become the concrete trained
suffixes in sglang's fused vocabulary, and Qwen3.5 GDN split projections (``in_proj_qkv``/``in_proj_z``,
``in_proj_b``/``in_proj_a``) are re-laid out into sglang's natively stacked forms bit-for-bit.
The ``sglang_ext_models`` package (activated by the sampler whenever LoRA is on) teaches sglang the module
geometry these forms need (``in_proj_ba``, Qwen4's fused projections)."""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

# peft suffix -> sglang fused module name. q/k/v and gate/up are folded by sglang's own
# get_normalized_target_modules too; the GDN folds are Qwen3.5-specific and not in sglang's map.
_SUFFIX_TO_SGLANG = {
    'q_proj': 'qkv_proj',
    'k_proj': 'qkv_proj',
    'v_proj': 'qkv_proj',
    'gate_proj': 'gate_up_proj',
    'up_proj': 'gate_up_proj',
    'in_proj_qkv': 'in_proj_qkvz',
    'in_proj_z': 'in_proj_qkvz',
    'in_proj_b': 'in_proj_ba',
    'in_proj_a': 'in_proj_ba',
}

# Leaf names are Python identifiers, not just letters: mcore spells the MLP/expert projections
# linear_fc1 / linear_fc2, and a letters-only class drops their factors from the declared targets
# while the weights still ship, so the engine silently serves a different policy than the trainer.
_LORA_KEY_RE = re.compile(r'\.([A-Za-z_][A-Za-z0-9_]*)\.lora_([AB])\.')


def trained_suffixes(state_dict_keys) -> list[str]:
    """The module suffixes that actually carry LoRA factors, read from the weight keys."""
    modules = set()
    for key in state_dict_keys:
        match = _LORA_KEY_RE.search(key)
        if match:
            modules.add(match.group(1))
    return sorted(modules)


def normalize_target_modules(suffixes) -> list[str]:
    """Map peft module suffixes into sglang's fused target-module vocabulary (sorted, deduped)."""
    fused = {_SUFFIX_TO_SGLANG.get(name, name) for name in suffixes}
    return sorted(fused)


def needs_normalization(adapter_config: dict[str, Any], state_dict_keys) -> bool:
    """True when target_modules is a non-shorthand (regex) string, or the weights carry a GDN split
    sglang does not stack natively (in_proj_qkv / in_proj_b / in_proj_a)."""
    target = adapter_config.get('target_modules')
    if isinstance(target, str) and target not in ('all', 'all-linear'):
        return True
    suffixes = set(trained_suffixes(state_dict_keys))
    return bool(suffixes & {'in_proj_qkv', 'in_proj_b', 'in_proj_a'})


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get('text_config', config)


def transform_state_dict(state_dict: dict[str, Any], model_config: dict[str, Any]) -> dict[str, Any]:
    """Re-layout GDN split LoRA factors into the forms sglang stacks natively. Pure tensor re-layout.

    Non-GDN keys pass through unchanged. ``model_config`` is the base model's config.json (text dims).
    """
    import torch

    out: dict[str, Any] = {}
    # group keys by (prefix, module, factor) so we can find the qkv/z and b/a partners
    for name, tensor in state_dict.items():
        match = _LORA_KEY_RE.search(name)
        if not match:
            out[name] = tensor
            continue
        module, factor = match.group(1), match.group(2)
        if module in ('in_proj_qkv', 'in_proj_b'):
            continue  # handled together with its partner below
        if module == 'in_proj_z':
            # keep z as its own split key; the qkv partner is expanded next to it
            out[name] = tensor
            continue
        if module == 'in_proj_a':
            continue  # handled with in_proj_b
        out[name] = tensor

    # expand in_proj_qkv -> in_proj_q/k/v (shared A, B row-split [q|k|v])
    for name, tensor in list(state_dict.items()):
        match = _LORA_KEY_RE.search(name)
        if not match or match.group(1) != 'in_proj_qkv':
            continue
        factor = match.group(2)
        prefix = name[:match.start(1)]
        if factor == 'A':
            for sub in ('q', 'k', 'v'):
                out[f'{prefix}in_proj_{sub}.lora_A.weight'] = tensor.clone()
        else:
            # The GDN head dims are read only once a GDN factor is met: a non-GDN adapter (regex
            # target_modules included) never gets here and its config carries no such keys.
            cfg = _text_config(model_config)
            key_dim = int(cfg['linear_key_head_dim']) * int(cfg['linear_num_key_heads'])
            value_dim = int(cfg['linear_value_head_dim']) * int(cfg['linear_num_value_heads'])
            b_q, b_k, b_v = torch.split(tensor, [key_dim, key_dim, value_dim], dim=0)
            out[f'{prefix}in_proj_q.lora_B.weight'] = b_q.clone()
            out[f'{prefix}in_proj_k.lora_B.weight'] = b_k.clone()
            out[f'{prefix}in_proj_v.lora_B.weight'] = b_v.clone()

    # merge in_proj_b + in_proj_a -> pre-stacked in_proj_ba (A along rank, B along output)
    for name, tensor in list(state_dict.items()):
        match = _LORA_KEY_RE.search(name)
        if not match or match.group(1) != 'in_proj_b':
            continue
        factor = match.group(2)
        prefix = name[:match.start(1)]
        a_name = f'{prefix}in_proj_a.lora_{factor}.weight'
        a_tensor = state_dict.get(a_name)
        if a_tensor is None:
            # no partner: keep b as-is under its own name (sglang would need it targeted separately)
            out[f'{prefix}in_proj_b.lora_{factor}.weight'] = tensor
            continue
        out[f'{prefix}in_proj_ba.lora_{factor}.weight'] = torch.cat([tensor, a_tensor], dim=0)
    return out


def normalized_config(adapter_config: dict[str, Any], state_dict_keys) -> dict[str, Any]:
    """A copy of adapter_config.json with target_modules set to the fused trained suffix list."""
    cfg = dict(adapter_config)
    cfg['target_modules'] = normalize_target_modules(trained_suffixes(state_dict_keys))
    return cfg


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj, key=str)
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def write_adapter(dst: str,
                  state_dict: dict[str, Any],
                  adapter_config: dict[str, Any],
                  link_from: str | None = None) -> None:
    """Write ``state_dict`` and ``adapter_config`` as a peft adapter directory under ``dst``.

    Other files of ``link_from`` (tokenizer, readme) are symlinked in instead of copied.
    """
    from safetensors.torch import save_file

    os.makedirs(dst, exist_ok=True)
    save_file({
        k: v.contiguous()
        for k, v in state_dict.items()
    },
              os.path.join(dst, 'adapter_model.safetensors'),
              metadata={'format': 'pt'})
    with open(os.path.join(dst, 'adapter_config.json'), 'w', encoding='utf-8') as f:
        json.dump(adapter_config, f, indent=2, ensure_ascii=False, default=_json_default)
    for entry in os.listdir(link_from) if link_from else ():
        if entry in ('adapter_config.json', 'adapter_model.safetensors'):
            continue
        link = os.path.join(dst, entry)
        if not os.path.exists(link):
            os.symlink(os.path.join(link_from, entry), link)


def materialize_normalized_adapter(src_dir: str, model_config: dict[str, Any], cache_root: str) -> str:
    """Write a normalized copy of the adapter directory ``src_dir`` under ``cache_root`` and return its path.

    The source is never modified; the copy is keyed by the source path, the normalized config and the
    weight names and shapes, which is a content fingerprint only for a directory that never changes. An
    adapter rewritten in place on every sync is normalized by the caller instead.
    """
    from safetensors import safe_open

    with safe_open(os.path.join(src_dir, 'adapter_model.safetensors'), framework='pt') as f:
        keys = list(f.keys())
        state_dict = {k: f.get_tensor(k) for k in keys}
    with open(os.path.join(src_dir, 'adapter_config.json'), encoding='utf-8') as f:
        adapter_config = json.load(f)

    new_state = transform_state_dict(state_dict, model_config)
    new_config = normalized_config(adapter_config, keys)
    digest = hashlib.sha256()
    digest.update(os.path.abspath(src_dir).encode())
    digest.update(json.dumps(new_config, sort_keys=True).encode())
    for k in sorted(new_state):
        digest.update(k.encode())
        digest.update(tuple(new_state[k].shape).__repr__().encode())
    dst = os.path.join(cache_root, digest.hexdigest()[:32])
    if os.path.isfile(os.path.join(dst, 'adapter_model.safetensors')):
        return dst
    write_adapter(dst, new_state, new_config, link_from=src_dir)
    return dst

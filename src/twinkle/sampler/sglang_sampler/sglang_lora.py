# Copyright (c) ModelScope Contributors. All rights reserved.
"""Normalize a PEFT LoRA adapter into the layout sglang's LoRA engine can serve faithfully.

Two gaps between a dev/peft checkpoint and sglang 0.5.x are bridged here, both without touching the
user's checkpoint and without dropping any trained delta:

1. ``adapter_config.json`` ``target_modules`` may be a REGEX string (dev writes ``target_regex``).
   sglang only accepts a list of module suffixes or the ``all``/``all-linear`` shorthands; any other
   string raises at ``load_lora_adapter`` time. We replace it with the concrete TRAINED suffixes,
   mapped into sglang's fused module vocabulary.

2. Qwen3.5's GatedDeltaNet input projections are stored by HF/peft as the split modules
   ``in_proj_qkv`` + ``in_proj_z`` and ``in_proj_b`` + ``in_proj_a``, while sglang fuses them into
   ``in_proj_qkvz`` (4 stacked slices q/k/v/z) and ``in_proj_ba`` (2 stacked slices b/a). sglang's
   weight normalizer understands the four-way q/k/v/z split (and the standard q/k/v, gate/up splits),
   but NOT the two-way ``in_proj_qkv``+``in_proj_z`` form, and it has no ``in_proj_ba`` normalizer at
   all. We therefore rewrite the weights into exactly the forms sglang stacks natively:

   - ``in_proj_qkv`` (one shared A, B rows [q|k|v]) + ``in_proj_z`` -> the four split keys
     ``in_proj_q``/``in_proj_k``/``in_proj_v``/``in_proj_z`` (A replicated across q/k/v, B row-split),
     which ``LoRAAdapter._normalize_in_proj_qkvz`` concatenates into the stacked buffer.
   - ``in_proj_b`` + ``in_proj_a`` -> a pre-stacked ``in_proj_ba`` (A concatenated along rank, B along
     output), the exact layout sglang's merged-column LoRA buffer expects (stacked_multiply=2).

   Every rewrite is a pure re-layout of the same factors: each output slice's delta ``B_slice @ A_slice``
   is preserved bit-for-bit, so the served adapter matches the trained one.

The ``in_proj_ba`` target additionally needs sglang to know its hidden dims / stacking; that is supplied
by :mod:`twinkle.sampler.sglang_sampler.sglang_ext_models` (an external model package sglang imports in
every TP worker), activated by the sampler only when ``in_proj_ba`` is actually targeted.
"""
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

_LORA_KEY_RE = re.compile(r'\.([A-Za-z_]+)\.lora_([AB])\.')


def trained_suffixes(state_dict_keys) -> List[str]:
    """The module suffixes that actually carry LoRA factors, read from the weight keys."""
    modules = set()
    for key in state_dict_keys:
        match = _LORA_KEY_RE.search(key)
        if match:
            modules.add(match.group(1))
    return sorted(modules)


def normalize_target_modules(suffixes) -> List[str]:
    """Map peft module suffixes into sglang's fused target-module vocabulary (sorted, deduped)."""
    fused = {_SUFFIX_TO_SGLANG.get(name, name) for name in suffixes}
    return sorted(fused)


def needs_normalization(adapter_config: Dict[str, Any], state_dict_keys) -> bool:
    """Whether an adapter must be rewritten before sglang can load it faithfully.

    True when the config's target_modules is a non-shorthand string (regex), or when the weights carry
    a GDN split sglang does not stack natively (in_proj_qkv / in_proj_b / in_proj_a).
    """
    target = adapter_config.get('target_modules')
    if isinstance(target, str) and target not in ('all', 'all-linear'):
        return True
    suffixes = set(trained_suffixes(state_dict_keys))
    return bool(suffixes & {'in_proj_qkv', 'in_proj_b', 'in_proj_a'})


def _text_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('text_config', config)


def transform_state_dict(state_dict: Dict[str, Any], model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Re-layout GDN split LoRA factors into the forms sglang stacks natively. Pure tensor re-layout.

    Non-GDN keys pass through unchanged. ``model_config`` is the base model's config.json (text dims).
    """
    import torch

    out: Dict[str, Any] = {}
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


def normalized_config(adapter_config: Dict[str, Any], state_dict_keys) -> Dict[str, Any]:
    """A copy of adapter_config.json with target_modules set to the fused trained suffix list."""
    cfg = dict(adapter_config)
    cfg['target_modules'] = normalize_target_modules(trained_suffixes(state_dict_keys))
    return cfg


def materialize_normalized_adapter(src_dir: str, model_config: Dict[str, Any], cache_root: str) -> str:
    """Write a normalized copy of ``src_dir`` under ``cache_root`` and return its path.

    The source checkpoint is never modified. The copy is keyed by a content hash so repeated
    registrations reuse it. Only adapter_config.json and adapter_model.safetensors are rewritten;
    any other file (e.g. added-token tokenizer assets) is symlinked from the source.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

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
    os.makedirs(dst, exist_ok=True)
    save_file({k: v.contiguous() for k, v in new_state.items()},
              os.path.join(dst, 'adapter_model.safetensors'), metadata={'format': 'pt'})
    with open(os.path.join(dst, 'adapter_config.json'), 'w', encoding='utf-8') as f:
        json.dump(new_config, f, indent=2, ensure_ascii=False)
    for entry in os.listdir(src_dir):
        if entry in ('adapter_config.json', 'adapter_model.safetensors'):
            continue
        link = os.path.join(dst, entry)
        if not os.path.exists(link):
            os.symlink(os.path.join(src_dir, entry), link)
    return dst
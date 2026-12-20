# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from typing import List, Optional

from twinkle.utils import get_logger

logger = get_logger()


def is_lora_key(name: str) -> bool:
    """True for PEFT LoRA delta parameters."""
    return 'lora_A' in name or 'lora_B' in name or 'lora_embedding' in name


def normalize_param_name(name: str, keep_base_layer: bool) -> str:
    """Strip the PEFT wrapper prefixes a merged-weight receiver does not use.

    ``base_model.model.`` always goes; ``.base_layer`` (the frozen original under
    a LoRA layer) goes unless the receiver addresses it explicitly.
    """
    name = name.replace('base_model.model.', '')
    if not keep_base_layer:
        name = name.replace('.base_layer', '')
    return name


def convert_weight_keys(state_dict: dict[str, torch.Tensor], model) -> dict[str, torch.Tensor]:
    """Map transformers 5 runtime parameter names back to checkpoint keys.

    transformers 5.x keeps some weights in memory under names and layouts that differ from
    the checkpoint (MoE experts are fused into ``experts.gate_up_proj``, some modules are
    renamed) and only undoes that in ``save_pretrained``. A sampler's ``load_weights`` reads
    checkpoint keys, so every sender of a full model has to apply the same reversion.
    Models without conversion rules get their input back unchanged.

    A PEFT wrapper keeps its ``base_model.model.`` prefix (transformers scopes the conversion
    rules by that prefix, so the names still match) but inserts a ``.base_layer.`` segment
    into every LoRA-wrapped module; that segment is dropped so key-anchored rules still match.
    Callers strip the wrapper prefix afterwards with ``normalize_param_name``.
    """
    from peft import PeftModel
    from transformers.core_model_loading import revert_weight_conversion

    if isinstance(model, PeftModel):
        state_dict = {name.replace('.base_layer.', '.'): tensor for name, tensor in state_dict.items()}
    return revert_weight_conversion(model, state_dict)


def add_base_layer_suffix(name: str, model_keys: list[str] | None) -> str:
    """Rename to the ``.base_layer.*`` variant whenever the sampler exposes it.

    vLLM (enable_lora) exposes only the ``.base_layer.*`` param for some LoRA-wrapped modules.
    ``model_keys`` is the receiver's key set; when None the rename is applied unconditionally.
    """
    base_layer_name = None
    if name.endswith('.weight'):
        base_layer_name = f'{name[:-7]}.base_layer.weight'
        if not model_keys or base_layer_name in model_keys:
            name = base_layer_name
    elif name.endswith('.bias'):
        base_layer_name = f'{name[:-5]}.base_layer.bias'
        if not model_keys or base_layer_name in model_keys:
            name = base_layer_name
    # Expert (FusedMoE) weights keep their canonical names: vLLM's RoutedExperts loader maps them
    # itself, and a forced leaf ``.base_layer`` name would resolve to nothing.
    return name


def print_weight_example(names) -> None:
    """Log the first few synced names as a wiring sanity check."""
    for name in names[:3]:
        logger.debug(f'Sync weight: {name}')


def record_weight_fingerprint(via: str, side: str, seq: int, name: str, tensor, *, tag: str = '') -> None:
    """Append one weight's exact fingerprint to this side's reconciliation file, if the probe is on.

    Set ``TWINKLE_WEIGHT_SYNC_FINGERPRINT`` to a directory to enable; each process appends its own
    file and the two are compared offline. ``via`` names the call site so layers record separately;
    ``tag`` carries the site's identity (channel, rank) so rows can be paired across processes.
    """
    import json
    import os

    root = os.environ.get('TWINKLE_WEIGHT_SYNC_FINGERPRINT')
    if not root:
        return
    from twinkle.utils.torch_utils import bits_fingerprint
    os.makedirs(root, exist_ok=True)
    safe_tag = ''.join(ch if ch.isalnum() or ch in '-_' else '.' for ch in str(tag))
    path = os.path.join(root, f'weightsync.{via}.{side}{("." + safe_tag) if safe_tag else ""}.jsonl')
    with open(path, 'a') as handle:
        handle.write(
            json.dumps({
                'via': via,
                'side': side,
                'tag': str(tag),
                'seq': seq,
                'name': name,
                'shape': list(tensor.shape),
                'dtype': str(tensor.dtype),
                'bits': bits_fingerprint(tensor),
            }) + '\n')


def record_delta_flush_fingerprint(side: str, seq: int, named, rank) -> None:
    """Fingerprint one delta flush's weight payload for transport reconciliation (env-gated).

    The collect transport pairs send/recv by (name, flush occurrence); only the weight payload is
    fingerprinted -- ``__delta_spec__`` is the manifest, not the weights.
    """
    for name, tensor in named:
        if name in ('__values__', '__positions__'):
            record_weight_fingerprint('delta', side, seq, name, tensor, tag=f'rank{rank}')

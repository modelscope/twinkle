# Copyright (c) ModelScope Contributors. All rights reserved.
import re
import torch
from typing import Dict, Tuple

# Per-expert packed MoE LoRA keys, e.g.
# ``model.language_model.layers.0.mlp.experts.7.gate_up_proj.lora_A.weight``.
_PACKED_EXPERT_LORA_RE = re.compile(
    r'^(?P<prefix>.+\.experts)\.(?P<index>\d+)\.(?P<projection>gate_up_proj|down_proj)\.'
    r'(?P<factor>lora_A|lora_B)\.weight$')
_SPLIT_EXPERT_LORA_RE = re.compile(r'^.+\.experts\.\d+\.(?:gate_proj|up_proj)\.lora_[AB]\.weight$')
_PER_EXPERT_KEY_RE = re.compile(r'^(?P<prefix>.+\.experts)\.\d+\.')
_FUSED_EXPERT_LORA_RE = re.compile(r'^(?P<prefix>.+\.experts)(?:\.base_layer)?\.lora_(?:A|B)\.weight$')
_PROJECTIONS = ('gate_up_proj', 'down_proj')
_FACTORS = ('lora_A', 'lora_B')


def has_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter carries per-expert packed MoE LoRA tensors."""
    # Both layouts contain down_proj. Only packed experts have gate_up_proj.
    projections = {match['projection'] for name in tensors if (match := _PACKED_EXPERT_LORA_RE.match(name))}
    if projections == {'down_proj'} and not any(_SPLIT_EXPERT_LORA_RE.match(name) for name in tensors):
        raise ValueError('MoE LoRA has only down_proj, expected gate_up_proj or split gate_proj/up_proj')
    return 'gate_up_proj' in projections


def has_fused_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter already carries vLLM's fused (3D) MoE LoRA layout."""
    return any(_FUSED_EXPERT_LORA_RE.match(name) for name in tensors)


def fuse_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Rewrite per-expert packed MoE LoRA tensors into vLLM's 3D fused layout.

    vLLM's ``LoRAModelManager._convert_3d_to_2d_moe_lora`` reads one fused pair per layer --
    ``{module}.base_layer.lora_{A,B}`` for gate_up_proj and ``{module}.lora_{A,B}`` for down_proj --
    and splits them back into per-expert ``[w1, w2, w3]`` itself, so gate/up ordering and EP slicing
    stay the engine's decision. Its reshapes fix the layout this function must produce:
    ``lora_A`` rows are expert-major (``expert * rank + r``) and ``lora_B`` columns are rank-major
    (``r * num_experts + expert``).
    """
    groups: Dict[Tuple[str, str, str], Dict[int, str]] = {}
    for name in tensors:
        match = _PACKED_EXPERT_LORA_RE.match(name)
        if match is None:
            continue
        key = (match['prefix'], match['projection'], match['factor'])
        groups.setdefault(key, {})[int(match['index'])] = name
    if not groups:
        return tensors, False

    fused = dict(tensors)
    for prefix in sorted({key[0] for key in groups}):
        names: Dict[Tuple[str, str], Dict[int, str]] = {}
        for projection in _PROJECTIONS:
            for factor in _FACTORS:
                found = groups.get((prefix, projection, factor))
                if found is None:
                    raise ValueError(f'MoE LoRA for {prefix} is missing {projection}.{factor}')
                if set(found) != set(range(len(found))):
                    raise ValueError(f'MoE LoRA for {prefix}.{projection}.{factor} must cover experts '
                                     f'0..{len(found) - 1}, got {sorted(found)[:8]}')
                names[(projection, factor)] = found

        num_experts = len(names[('gate_up_proj', 'lora_A')])
        gate_up_a = tensors[names[('gate_up_proj', 'lora_A')][0]]
        gate_up_b = tensors[names[('gate_up_proj', 'lora_B')][0]]
        down_a = tensors[names[('down_proj', 'lora_A')][0]]
        down_b = tensors[names[('down_proj', 'lora_B')][0]]
        rank = gate_up_a.shape[0]
        if not (gate_up_b.shape[1] == rank and down_a.shape[0] == rank and down_b.shape[1] == rank):
            raise ValueError(f'MoE LoRA for {prefix} mixes ranks: gate_up A {tuple(gate_up_a.shape)}, '
                             f'gate_up B {tuple(gate_up_b.shape)}, down A {tuple(down_a.shape)}, '
                             f'down B {tuple(down_b.shape)}')

        stacked = {
            ('gate_up_proj', 'lora_A'):
            torch.empty((num_experts, rank, gate_up_a.shape[1]), dtype=gate_up_a.dtype, device=gate_up_a.device),
            ('gate_up_proj', 'lora_B'):
            torch.empty((gate_up_b.shape[0], rank, num_experts), dtype=gate_up_b.dtype, device=gate_up_b.device),
            ('down_proj', 'lora_A'):
            torch.empty((num_experts, rank, down_a.shape[1]), dtype=down_a.dtype, device=down_a.device),
            ('down_proj', 'lora_B'):
            torch.empty((down_b.shape[0], rank, num_experts), dtype=down_b.dtype, device=down_b.device),
        }
        for index in range(num_experts):
            stacked[('gate_up_proj', 'lora_A')][index] = fused.pop(names[('gate_up_proj', 'lora_A')][index])
            stacked[('gate_up_proj', 'lora_B')][:, :, index] = fused.pop(names[('gate_up_proj', 'lora_B')][index])
            stacked[('down_proj', 'lora_A')][index] = fused.pop(names[('down_proj', 'lora_A')][index])
            stacked[('down_proj', 'lora_B')][:, :, index] = fused.pop(names[('down_proj', 'lora_B')][index])

        leftover = [name for name in fused if _PER_EXPERT_KEY_RE.match(name) and name.startswith(prefix + '.')]
        if leftover:
            raise ValueError(f'{prefix} mixes packed and split per-expert MoE LoRA layouts, e.g. {leftover[:2]}')

        fused[f'{prefix}.base_layer.lora_A.weight'] = stacked[('gate_up_proj',
                                                               'lora_A')].reshape(rank * num_experts, -1)
        fused[f'{prefix}.base_layer.lora_B.weight'] = stacked[('gate_up_proj',
                                                               'lora_B')].reshape(gate_up_b.shape[0],
                                                                                  rank * num_experts)
        fused[f'{prefix}.lora_A.weight'] = stacked[('down_proj', 'lora_A')].reshape(rank * num_experts, -1)
        fused[f'{prefix}.lora_B.weight'] = stacked[('down_proj', 'lora_B')].reshape(down_b.shape[0], rank * num_experts)

    return fused, True

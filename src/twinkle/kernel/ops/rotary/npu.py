# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused RoPE impls for Ascend NPU (lazy ``torch_npu`` import)."""

from __future__ import annotations

import torch


def _resolve_unsqueeze_dim(position_ids=None, unsqueeze_dim=1):
    if isinstance(position_ids, int) and unsqueeze_dim == 1:
        return position_ids
    return unsqueeze_dim


def _make_apply_npu_rotary_single():
    """Closure with per-shape Partial-RoPE detection cache."""
    _cached_partial: dict[tuple[int, int], bool] = {}

    def _apply_one(x, cos, sin):
        import torch_npu

        rotary_dim = cos.shape[-1]
        head_dim = x.shape[-1]
        shape_key = (rotary_dim, head_dim)

        use_partial = _cached_partial.get(shape_key)
        if use_partial is None:
            use_partial = rotary_dim < head_dim
            _cached_partial[shape_key] = use_partial

        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        if use_partial:
            x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
            x_embed = torch_npu.npu_rotary_mul(x_rot, cos, sin).to(x.dtype)
            return torch.cat([x_embed, x_pass], dim=-1)
        return torch_npu.npu_rotary_mul(x, cos, sin).to(x.dtype)

    return _apply_one


_apply_npu_rotary_single = _make_apply_npu_rotary_single()


def _apply_npu_rotary_emb(q, k, cos, sin):
    return _apply_npu_rotary_single(q, cos, sin), _apply_npu_rotary_single(k, cos, sin)


def npu_apply_rotary_pos_emb(q, k=None, cos=None, sin=None, position_ids=None, unsqueeze_dim=1):
    """Fused RoPE via ``torch_npu.npu_rotary_mul`` with Partial-RoPE and single-tensor support."""
    unsqueeze_dim = _resolve_unsqueeze_dim(position_ids, unsqueeze_dim)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    if k is None:
        return _apply_npu_rotary_single(q, cos, sin)
    return _apply_npu_rotary_emb(q, k, cos, sin)


def npu_apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Multimodal RoPE for Qwen2.5-VL with Partial-RoPE support."""
    mrope_section = mrope_section * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    return _apply_npu_rotary_emb(q, k, cos, sin)

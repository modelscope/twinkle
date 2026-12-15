# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused GeGLU forward for Ascend NPU."""

from __future__ import annotations

import torch

# CANN `npu_geglu` approximate modes verified against PyTorch F.gelu:
#   approximate=0 -> exact erf GELU (F.gelu(..., approximate='none'))
#   approximate=1 -> tanh GELU approximation (F.gelu(..., approximate='tanh'))
_TANH_ACT_NAMES = frozenset({'PytorchGELUTanh', 'NewGELUActivation'})
_ERF_ACT_NAMES = frozenset({'GELUActivation'})


def _resolve_geglu_approximate(module) -> int | None:
    """Resolve CANN ``npu_geglu`` ``approximate`` mode from the MLP's activation.

    Returns ``1`` for tanh-approximated GELU (Gemma / Gemma2 / Gemma3 / Gemma4
    default), ``0`` for exact erf GELU, or ``None`` for unsupported activations
    (triggering an eager fallback).
    """
    act_fn = getattr(module, 'act_fn', None) or getattr(module, 'activation_fn', None)
    if act_fn is None:
        return 1
    cls_name = act_fn.__class__.__name__
    if cls_name in _TANH_ACT_NAMES:
        return 1
    if cls_name in _ERF_ACT_NAMES:
        return 0
    if cls_name == 'GELU':
        return 1 if getattr(act_fn, 'approximate', 'none') == 'tanh' else 0
    return None


def npu_geglu_forward(self, hidden_state):
    """Fused Gemma-style GeGLU via ``torch_npu.npu_geglu``.

    Used as a class-attribute replacement on HF GeGLU MLP classes
    (Gemma / Gemma2 / Gemma3 / Gemma4).
    Required instance attributes: ``down_proj`` plus either ``gate_up_proj``
    or ``gate_proj`` and ``up_proj``.
    """
    approx = _resolve_geglu_approximate(self)
    if approx is None:
        act_fn = getattr(self, 'act_fn', None) or self.activation_fn
        if hasattr(self, 'gate_up_proj'):
            gate, up = self.gate_up_proj(hidden_state).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(hidden_state), self.up_proj(hidden_state)
        return self.down_proj(act_fn(gate) * up)

    import torch_npu

    if hasattr(self, 'gate_up_proj'):
        gate_up = self.gate_up_proj(hidden_state)
    else:
        gate_up = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
    # activate_left=True applies GELU to the left half (gate) and multiplies by the right half (up).
    activated = torch_npu.npu_geglu(gate_up, dim=-1, approximate=approx, activate_left=True)[0]
    return self.down_proj(activated)

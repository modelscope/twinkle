# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused SwiGLU forward for Ascend NPU."""

from __future__ import annotations

import torch


def npu_swiglu_forward(self, hidden_state):
    """Fused SwiGLU for separate (``gate_proj``/``up_proj`` or ``w1``/``w3``) or fused (``gate_up_proj``) MLPs.

    Used as a class-attribute replacement on HF MLP classes.
    Required instance attributes: ``down_proj`` plus either ``gate_up_proj``
    (Phi3 / GLM4) or ``gate_proj`` and ``up_proj`` (Qwen / Llama / Mistral / ...),
    or ``w1``, ``w3``, and ``w2`` (Mixtral 4.x).
    """
    import torch_npu

    if hasattr(self, 'gate_up_proj'):
        gate_up = self.gate_up_proj(hidden_state)
        down_proj = self.down_proj
    elif hasattr(self, 'gate_proj'):
        gate_up = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
        down_proj = self.down_proj
    elif hasattr(self, 'w1') and hasattr(self, 'w2') and hasattr(self, 'w3'):
        gate_up = torch.cat((self.w1(hidden_state), self.w3(hidden_state)), dim=-1)
        down_proj = self.w2
    else:
        raise AttributeError(
            f'{type(self).__name__} lacks expected SwiGLU projections (gate_up_proj, gate_proj/up_proj, or w1/w2/w3).')
    return down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused SwiGLU forward for Ascend NPU."""
from __future__ import annotations

import torch


def npu_swiglu_forward(self, hidden_state):
    """Fused SwiGLU for separate (``gate_proj``/``up_proj``) or fused (``gate_up_proj``) MLPs.

    Used as a class-attribute replacement on HF MLP classes.
    Required instance attributes: ``down_proj`` plus either ``gate_up_proj``
    (Phi3 / GLM4) or ``gate_proj`` and ``up_proj`` (Qwen / Llama / Mistral / ...).
    """
    import torch_npu
    if hasattr(self, 'gate_up_proj'):
        gate_up = self.gate_up_proj(hidden_state)
    else:
        gate_up = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
    return self.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))

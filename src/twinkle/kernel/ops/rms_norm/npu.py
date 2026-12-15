# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused RMSNorm impls for Ascend NPU.

Designed for class-replacement: do not define ``__init__``; rely on the
attributes already present on the original instance.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from twinkle import get_logger

logger = get_logger()

# Resolved once at import: matches the legacy "patch-time, process-wide" invariant.
# Mid-process env mutation will not retroactively change behavior.
_FORCE_FP32 = os.environ.get('TWINKLE_NPU_GATED_RMSNorm_FP32', '0').lower() in ('1', 'true', 'on', 'yes')


class NpuRMSNorm(nn.Module):
    """Class-replacement impl for HF RMSNorm variants.

    Required instance attributes (provided by the original class):
      - ``weight``: ``nn.Parameter`` (optional when ``with_scale=False``, e.g. Gemma4)
      - ``variance_epsilon`` *or* ``eps``: float
    Optional instance attributes:
      - ``with_scale``: bool (Gemma4 unscaled RMSNorm when False)
      - ``group_size``: int | None (Qwen4-MoE grouped RMSNorm)
    """

    _npu_residual_offset: bool | None = None

    def _twinkle_residual_param(self) -> bool:
        """Detect residual parameterization (e.g. Gemma1/2/3, Qwen3.5, Qwen4-MoE: scale = 1 + weight)."""
        if self._npu_residual_offset is not None:
            return self._npu_residual_offset
        cached = getattr(self, '_twinkle_residual_cached', None)
        if cached is None:
            # Gemma4 uses `eps` with `with_scale` and offset=0.0; legacy zero-centered
            # norms (Gemma1/2/3, Qwen3.5, Qwen4-MoE) use `eps` without `with_scale`.
            cached = not hasattr(self, 'variance_epsilon') and not hasattr(self, 'with_scale')
            self._twinkle_residual_cached = cached
            if cached:
                logger.debug('[NPU] NpuRMSNorm using residual parameterization (1.0 + weight)')
        return cached

    def _twinkle_eps(self) -> float:
        return getattr(self, 'variance_epsilon', getattr(self, 'eps', 1e-6))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        import torch_npu

        input_dtype = hidden_states.dtype
        target_dtype = torch.float32 if _FORCE_FP32 else input_dtype
        if _FORCE_FP32:
            hidden_states = hidden_states.to(torch.float32)

        eps = self._twinkle_eps()
        weight = getattr(self, 'weight', None)
        has_scale = weight is not None and getattr(self, 'with_scale', True)

        group_size = getattr(self, 'group_size', None)
        if group_size is not None:
            grouped = hidden_states.reshape(*hidden_states.shape[:-1], -1, group_size)
            ones = hidden_states.new_ones(group_size, dtype=target_dtype)
            normed = torch_npu.npu_rms_norm(grouped, ones, epsilon=eps)[0].flatten(-2)
            if not has_scale:
                return normed.to(input_dtype) if _FORCE_FP32 else normed
            if self._twinkle_residual_param():
                return (normed.float() * (1.0 + weight.float())).to(input_dtype)
            out = normed * weight.to(target_dtype)
            return out.to(input_dtype) if _FORCE_FP32 else out

        if not has_scale:
            scale = hidden_states.new_ones(hidden_states.shape[-1], dtype=target_dtype)
        elif self._twinkle_residual_param():
            scale = (1.0 + weight.float()).to(target_dtype)
        else:
            scale = weight.to(target_dtype)

        out = torch_npu.npu_rms_norm(hidden_states, scale, epsilon=eps)[0]
        return out.to(input_dtype) if _FORCE_FP32 else out


class NpuRMSNormZeroCentered(NpuRMSNorm):
    """Zero-centered RMSNorm (scale = 1.0 + weight): Gemma / Gemma2 / Gemma3 / Qwen3.5 / Qwen4-MoE."""

    _npu_residual_offset = True


class NpuRMSNormGemma4(NpuRMSNorm):
    """Gemma4 RMSNorm: offset=0.0 despite using ``eps``, with optional ``with_scale=False``."""

    _npu_residual_offset = False


def npu_gated_rms_norm_forward(self, hidden_states, gate=None):
    """Forward replacement for Gated RMSNorm variants (e.g. Qwen3.5-MoE, Qwen4-MoE)."""
    import torch_npu

    input_dtype = hidden_states.dtype
    _eps = getattr(self, 'variance_epsilon', getattr(self, 'eps', 1e-6))

    if _FORCE_FP32:
        hidden_states = hidden_states.to(torch.float32)
        weight = self.weight.to(torch.float32)
        gate = gate.to(torch.float32) if gate is not None else None
    else:
        weight = self.weight.to(input_dtype)

    hidden_states = torch_npu.npu_rms_norm(hidden_states, weight, epsilon=_eps)[0]
    if gate is not None:
        activation = getattr(self, 'activation', 'silu')
        if activation == 'silu':
            hidden_states = hidden_states * F.silu(gate)
        else:
            from transformers.activations import ACT2FN

            hidden_states = hidden_states * ACT2FN[activation](gate.to(torch.float32))
    return hidden_states.to(input_dtype)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Liger fused lm_head + cross-entropy loss.

Caller constraints: labels are pre-shifted by the template (never re-shift here); under
``fused_lm_head`` the forward runs with an identity lm_head, so ``outputs['logits']`` is the
last hidden state ``[B, T, H]`` and the lm_head module is stashed under ``outputs['lm_head']``
(absent it, the loss falls back to standard CE on materialised logits); under FSDP2 the caller
must barrier/synchronize before the first fused-CE step — the loss issues no drain itself.
"""
from __future__ import annotations

import contextlib
import torch
import torch.nn.functional as F
from typing import Optional

from twinkle import get_logger
from twinkle.data_format import LossOutput, ModelOutput
from .base import Loss

logger = get_logger()

# Lazily import Liger so the module loads even when liger_kernel is absent;
# the loss then raises a clear error only if actually constructed/used.
_LigerFLCEModule = None


def _get_liger_module():
    global _LigerFLCEModule
    if _LigerFLCEModule is not None:
        return _LigerFLCEModule
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _Mod  # noqa: F401
    _LigerFLCEModule = _Mod
    return _LigerFLCEModule


def _align_hidden_dtype(hidden, weight):
    """Cast hidden states to the projection weight's dtype.

    The identity lm_head skips the autocast ``Linear`` that would cast fp32 hidden states down,
    so re-apply that cast here: the fused kernel and the ``F.linear`` fallback both require
    matching dtypes.
    """
    return hidden if hidden.dtype == weight.dtype else hidden.to(weight.dtype)


@contextlib.contextmanager
def _readable_weight(param):
    """Yield ``param`` fully readable, gathering whichever sharding owns it.

    The identity lm_head forward never unshards, so the reader gathers itself; ZeRO-3 shards are
    plain tensors carrying ``ds_id`` with numel 0, not DTensors. Gather is read-only (the lm_head
    is frozen under LoRA), leaving the optimizer's shard untouched.
    """
    if hasattr(param, 'full_tensor'):
        yield param.full_tensor()
    elif hasattr(param, 'ds_id'):
        from deepspeed.runtime.zero import GatheredParameters
        with GatheredParameters([param]):
            yield param
    else:
        yield param


class LigerFusedLinearCrossEntropyLoss(Loss):
    """Fused lm_head + cross-entropy loss (Liger kernel).

    Args:
        ignore_index: Label id treated as padding; masked inside the fused kernel.
        reduction: 'sum' (default) or 'mean'. With 'sum', ``calculate_loss`` accumulates the sum
            and the metric/gradient divide by ``num_tokens`` — same contract as
            ``CrossEntropyLoss(reduction='sum')``.
        label_smoothing: 0.0 (default) for hard labels; forwarded to Liger.
        softcap: Optional logit softcapping value (e.g. Gemma); None disables it.

    If the fused kernel raises for any reason, the loss logs one warning, marks the fused path
    broken (later calls skip straight to the fallback) and computes standard CE on logits
    materialised via ``F.linear(hidden, lm_head.weight)`` — NOT ``lm_head.forward``, which is
    identity under the patch. The guard is purely exception-based; no device probes.
    """

    # Keep outputs['logits'] (hidden states under the patch); skip logps; ask the forward to
    # skip the lm_head GEMM (Loss.fused_lm_head).
    require_logits = True
    require_logps = False
    fused_lm_head = True

    def __init__(self,
                 ignore_index: int = -100,
                 reduction: str = 'sum',
                 label_smoothing: float = 0.0,
                 softcap: float | None = None,
                 **kwargs):
        super().__init__()
        assert reduction in ('mean', 'sum'), f"reduction must be 'mean' or 'sum', got {reduction!r}"
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        self.softcap = softcap
        # Built on the first fused call, not here: a missing liger_kernel must degrade to the
        # materialised-CE fallback (see the class docstring) instead of failing at set_loss() time.
        self._liger = None
        self._fused_broken = False
        self._warned = False

    def micro_batch_scale(self, inputs, indices):
        from .cross_entropy import CrossEntropyLoss
        return CrossEntropyLoss.micro_batch_scale(self, inputs, indices)

    def batch_normalizer(self, inputs):
        from .cross_entropy import CrossEntropyLoss
        return CrossEntropyLoss.batch_normalizer(self, inputs)

    def _ensure_liger(self):
        if self._liger is None:
            self._liger = _get_liger_module()(
                ignore_index=self.ignore_index,
                reduction=self.reduction,
                label_smoothing=self.label_smoothing,
                softcap=self.softcap,
            )
        return self._liger

    def _materialise_ce(self, inputs, outputs, lm_head, hidden, **kwargs):
        """Materialise logits from the stashed lm_head weight (NOT its forward,
        which is identity under the patch) and run standard cross-entropy."""
        with contextlib.ExitStack() as stack:
            weight = stack.enter_context(_readable_weight(lm_head.weight))
            bias = getattr(lm_head, 'bias', None)
            if bias is not None:
                bias = stack.enter_context(_readable_weight(bias))
            hidden_flat = _align_hidden_dtype(hidden.reshape(-1, hidden.shape[-1]), weight)
            logits = F.linear(hidden_flat, weight, bias=bias)
            return self._logits_ce(inputs, outputs, logits.view(*hidden.shape[:-1], -1), **kwargs)

    def _logits_ce(self, inputs, outputs, logits, **kwargs):
        """Both fallback paths must use the same loss settings as the fused projection."""
        from .cross_entropy import CrossEntropyLoss
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        # Any separately requested logps predate softcapping and cannot represent smoothed targets.
        out = dict(outputs, logits=logits, logps=None)
        ce = CrossEntropyLoss(
            ignore_index=self.ignore_index, reduction=self.reduction, label_smoothing=self.label_smoothing)
        return ce(inputs, out, **kwargs)

    def __call__(self, inputs, outputs: ModelOutput, **kwargs):
        labels = inputs['labels']
        lm_head = outputs.get('lm_head')
        have_head = lm_head is not None and getattr(lm_head, 'weight', None) is not None

        if have_head and not self._fused_broken:
            # ── Fused path: hidden states + lm_head.weight ──
            hidden = outputs['logits']  # [B, T, H] under TransformersFusedCEPatch
            hidden_size = hidden.shape[-1]
            hidden_flat = hidden.reshape(-1, hidden_size)
            labels_flat = labels.reshape(-1).to(hidden_flat.device)
            # The identity-forward patch skips the lm_head forward that would auto-unshard the
            # weight, so gather it here (read-only; released before the fallback re-gathers).
            try:
                with _readable_weight(lm_head.weight) as weight:
                    hidden_flat = _align_hidden_dtype(hidden_flat, weight)
                    loss = self._ensure_liger()(weight, hidden_flat, labels_flat)
            except Exception as e:  # defensive, device-agnostic
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        '[LigerFusedLinearCrossEntropyLoss] fused kernel raised %r; '
                        'falling back to materialised cross-entropy (device-agnostic defensive '
                        'fallback). Subsequent calls skip the fused path. This is expected when '
                        'the device backend does not support the shape (e.g. Ascend chunked path '
                        'on some shapes, CUDA Triton compile failure).', e)
                self._fused_broken = True
                return self._materialise_ce(inputs, outputs, lm_head, hidden, **kwargs)
            if self.reduction == 'mean':
                # Already a per-token mean: num_tokens=0 tells calculate_loss not to divide again
                # (same contract as CrossEntropyLoss).
                return LossOutput(loss=loss, num_tokens=0)
            num_tokens = (labels != self.ignore_index).to(loss.device).sum().clamp(min=1)
            return LossOutput(loss=loss, num_tokens=num_tokens)

        if have_head:
            # fused path broken on a previous call -> materialise via the stashed weight
            return self._materialise_ce(inputs, outputs, lm_head, outputs['logits'], **kwargs)

        # ── Fallback: standard CE from materialised logits (forward without the patch) ──
        return self._logits_ce(inputs, outputs, outputs['logits'], **kwargs)

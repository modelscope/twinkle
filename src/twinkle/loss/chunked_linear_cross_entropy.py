# Copyright (c) ModelScope Contributors. All rights reserved.
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from twinkle.data_format import LossOutput
from .cross_entropy import CrossEntropyLoss
from .liger_fused_linear_cross_entropy import _align_hidden_dtype, _readable_weight
from .utils import count_loss_tokens


def _ce_dtype(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _softcap(logits, cap):
    return (logits / cap).tanh() if cap is not None else None


def _project(hidden, weight, bias, cap):
    logits = F.linear(hidden, weight, bias).to(_ce_dtype(weight))
    tanh = _softcap(logits, cap)
    return (logits if tanh is None else cap * tanh), tanh


def _chunk_loss(hidden, weight, bias, labels, valid, scale, smoothing, cap):
    logits, _ = _project(hidden, weight, bias, cap)
    loss = F.cross_entropy(logits, labels, reduction="none", label_smoothing=smoothing)
    if scale is not None:
        loss = loss * scale
    return loss.masked_fill(~valid, 0).sum()


def _chunk_grad(hidden, weight, bias, labels, valid, scale, smoothing, cap, upstream):
    logits, tanh = _project(hidden, weight, bias, cap)
    grad = logits.softmax(dim=-1)
    grad[torch.arange(labels.numel(), device=labels.device), labels] -= 1 - smoothing
    if smoothing:
        grad.sub_(smoothing / grad.shape[-1])
    if tanh is not None:
        grad.mul_(1 - tanh.square())
    if scale is not None:
        grad.mul_(scale[:, None])
    grad.mul_(upstream).masked_fill_(~valid[:, None], 0)
    # The gradient crosses the same cast as in linear(...).float().
    return grad.to(weight.dtype)


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, valid, scale, chunk_size, smoothing, cap):
        ctx.save_for_backward(hidden, weight, bias, labels, valid, scale)
        ctx.options = chunk_size, smoothing, cap
        total = hidden.new_zeros((), dtype=_ce_dtype(weight))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, labels.numel(), chunk_size):
                chunk = slice(start, start + chunk_size)
                total += _chunk_loss(
                    hidden[chunk],
                    weight,
                    bias,
                    labels[chunk],
                    valid[chunk],
                    None if scale is None else scale[chunk],
                    smoothing,
                    cap,
                )
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        hidden, weight, bias, labels, valid, scale = ctx.saved_tensors
        chunk_size, smoothing, cap = ctx.options
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        dtype = _ce_dtype(weight)
        dh = torch.zeros_like(hidden) if need_hidden else None
        dw = torch.zeros_like(weight, dtype=dtype) if need_weight else None
        db = torch.zeros_like(bias, dtype=dtype) if need_bias else None
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, labels.numel(), chunk_size):
                chunk = slice(start, start + chunk_size)
                h = hidden[chunk]
                grad = _chunk_grad(
                    h,
                    weight,
                    bias,
                    labels[chunk],
                    valid[chunk],
                    None if scale is None else scale[chunk],
                    smoothing,
                    cap,
                    upstream,
                )
                if dh is not None:
                    dh[chunk] = grad @ weight
                if dw is not None:
                    dw.addmm_(grad.T.to(dtype), h.to(dtype))
                if db is not None:
                    db.add_(grad.sum(dim=0, dtype=dtype))
                del grad
        return dh, None if dw is None else dw.to(weight.dtype), None if db is None else db.to(bias.dtype), *([None] * 6)


def _recomputable_param(stack, param):
    if param is None:
        return None
    if hasattr(param, "ds_id"):
        if param.requires_grad:
            raise ValueError("Chunked linear CE does not support a trainable ZeRO-3 output projection.")
        # The gather restores the empty ZeRO shard on exit. Keep an independent view of the
        # gathered storage (detach has a separate TensorImpl) for backward recomputation.
        with _readable_weight(param) as full:
            return full.detach()
    return stack.enter_context(_readable_weight(param))


class ChunkedLinearCrossEntropyLoss(CrossEntropyLoss):
    """Plain PyTorch causal-LM CE with token-chunked output projection and backward recomputation.

    The Transformers backend supplies hidden states and an internal linear head for labeled
    forwards without other logits consumers. Labels are already shifted by Twinkle templates.
    Sum reduction returns a token count; mean divides by the valid token count (not the sum
    of token weights). ``softcap`` applies the optional tanh cap to the logits entering CE.
    """

    require_logits = True
    require_logps = False
    fused_lm_head = True

    def __init__(
        self,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        reduction: str = "sum",
        label_smoothing: float = 0.0,
        softcap: float | None = None,
        skip_ignored_tokens: bool = True,
    ):
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if reduction not in ("sum", "mean"):
            raise ValueError("reduction must be 'sum' or 'mean'.")
        if not 0 <= label_smoothing <= 1:
            raise ValueError("label_smoothing must be in [0, 1].")
        if softcap is not None and not softcap > 0:
            raise ValueError("softcap must be positive.")
        super().__init__(ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
        self.chunk_size = chunk_size
        self.softcap = softcap
        self.skip_ignored_tokens = skip_ignored_tokens

    def _valid(self, labels):
        # Templates, packed-sequence unpacking and SP reserve -100 for masked/padded tokens.
        return (labels != -100) & (labels != self.ignore_index)

    def _count_tokens(self, inputs):
        mask = None if self.ignore_index == -100 else lambda _, labels: self._valid(labels)
        return [count_loss_tokens(row, self.ignore_index, loss_mask_fn=mask) for row in inputs]

    def micro_batch_scale(self, inputs, indices):
        if self.reduction == "sum":
            return 1.0
        counts = self._count_tokens(inputs)
        return sum(counts[i] for i in indices) / max(sum(counts), 1)

    def batch_normalizer(self, inputs):
        return sum(self._count_tokens(inputs)) if self.reduction == "sum" else None

    def __call__(self, inputs, outputs, **kwargs):
        source = outputs["logits"]
        labels = inputs["labels"].reshape(-1).to(device=source.device, dtype=torch.long)
        if labels.numel() != source.numel() // source.shape[-1]:
            raise ValueError("Labels must match the number of token rows in the model output.")
        valid = self._valid(labels)
        count = valid.sum().clamp_min(1)
        # Replace *all* ignored IDs (including positive IDs outside the vocabulary) before
        # indexing logits; genuinely out-of-range, unmasked labels still fail in PyTorch CE.
        labels = labels.masked_fill(~valid, 0)
        scale = inputs.get("loss_scale")
        if scale is not None:
            scale = torch.as_tensor(scale, device=source.device).detach().reshape(-1)
            if scale.numel() != labels.numel():
                raise ValueError(f"loss_scale has {scale.numel()} elements, expected {labels.numel()} to match labels.")

        head = outputs.get("lm_head")
        source = source.reshape(-1, source.shape[-1])
        if head is None:
            # The caller asked for real logits. Do not use any separately requested logps:
            # label smoothing and softcapping must use the vocabulary distribution.
            logits = source.to(_ce_dtype(source))
            if self.softcap is not None:
                logits = self.softcap * _softcap(logits, self.softcap)
            per_token = F.cross_entropy(logits, labels, reduction="none", label_smoothing=self.label_smoothing)
            if scale is not None:
                per_token = per_token * scale.to(per_token.dtype)
            total = per_token.masked_fill(~valid, 0).sum()
        else:
            if self.skip_ignored_tokens:
                indices = valid.nonzero(as_tuple=True)[0]
                if indices.numel() != valid.numel():
                    source = source.index_select(0, indices)
                    labels, valid = labels[indices], valid[indices]
                    if scale is not None:
                        scale = scale[indices]
            with ExitStack() as stack:
                weight = _recomputable_param(stack, head.weight)
                bias = _recomputable_param(stack, getattr(head, "bias", None))
                hidden = _align_hidden_dtype(source, weight)
                total = _ChunkedLinearCE.apply(
                    hidden,
                    weight,
                    bias,
                    labels,
                    valid,
                    None if scale is None else scale.to(_ce_dtype(weight)),
                    self.chunk_size,
                    self.label_smoothing,
                    self.softcap,
                )
        return (
            LossOutput(loss=total / count, num_tokens=0)
            if self.reduction == "mean"
            else LossOutput(loss=total, num_tokens=count)
        )

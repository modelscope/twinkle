# Copyright (c) ModelScope Contributors. All rights reserved.
"""Token-chunked linear + selective log-softmax with backward recomputation.

Computes per-token log-probabilities (and optionally entropies) directly from hidden states
and the output-projection weight. Unlike the reference path, logits are never materialized
for the whole token batch: forward and backward each hold at most one ``[chunk_rows, V_local]``
fp32 tile. Supports vocab-parallel TP (weight sharded on dim 0) and an optional bias.

The forward statistics (max, logsumexp, target logit, entropy), logps and entropies are computed
in fp32. Gradients follow the materialized path ``F.linear -> log_softmax -> gather``: hidden
gradients accumulate in fp32 before casting, while weight/bias gradients accumulate in the
weight/bias dtype (matching the dense path's gradient buffer dtype). Under bf16/fp16, token
chunking changes the GEMM tiling of the weight gradient, so a multi-chunk call may differ from a
single dense GEMM by O(dtype epsilon) (~0.4% relative for bf16), independent of the chunk count.

This path is mathematically equivalent to, but not bitwise identical with, the materialized
``selective_log_softmax`` reference: entropy normalizes with ``max + log(sum(exp(z - max)))``
while the reference uses ``torch.logsumexp`` / ``torch.softmax``, so fp32 entropy differs by
about one ulp. Parity tests compare with dtype tolerances; regression legs that require
bit-identical outputs must keep ``fused_log_probs`` disabled.
"""
from __future__ import annotations

import math
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from typing import Optional

_DEFAULT_CHUNK_BYTES = 128 << 20


def _resolve_chunk_rows(rows: int, local_vocab: int, chunk_rows: int | None) -> int:
    if chunk_rows is not None:
        if not isinstance(chunk_rows, int) or chunk_rows <= 0:
            raise ValueError(f'chunk_rows must be a positive integer, got {chunk_rows!r}')
        return min(chunk_rows, rows) if rows else chunk_rows
    env_rows = os.environ.get('TWINKLE_FUSED_LOGPS_CHUNK_ROWS')
    if env_rows:
        value = int(env_rows)
        if value <= 0:
            raise ValueError(f'TWINKLE_FUSED_LOGPS_CHUNK_ROWS must be positive, got {value}')
        return min(value, rows) if rows else value
    budget = int(os.environ.get('TWINKLE_FUSED_LOGPS_CHUNK_BYTES', str(_DEFAULT_CHUNK_BYTES)))
    rows_per_chunk = max(1, budget // max(local_vocab * 4, 1))
    return min(rows_per_chunk, rows) if rows else rows_per_chunk


def _tp_info(tp_group, local_vocab: int, vocab_size: int | None):
    if tp_group is None or not (dist.is_available() and dist.is_initialized()):
        tp_size, tp_rank = 1, 0
    else:
        tp_size = dist.get_world_size(tp_group)
        tp_rank = dist.get_rank(tp_group)
    total_vocab = local_vocab * tp_size
    if vocab_size is None:
        vocab_size = total_vocab
    if not 0 < vocab_size <= total_vocab:
        raise ValueError(f'vocab_size must be in (0, {total_vocab}], got {vocab_size}')
    vocab_start = tp_rank * local_vocab
    valid_cols = max(0, min(vocab_size - vocab_start, local_vocab))
    return tp_size, vocab_start, valid_cols, vocab_size


class _ChunkedLinearLogps(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, temperature, return_entropy, chunk_rows, tp_group, vocab_start,
                valid_cols, vocab_size):
        rows = hidden.shape[0]
        local_vocab = weight.shape[0]
        tp_size = (
            dist.get_world_size(tp_group)
            if tp_group is not None and dist.is_available() and dist.is_initialized() else 1)
        device = hidden.device
        logps = torch.empty(rows, dtype=torch.float32, device=device)
        log_norm = torch.empty(rows, dtype=torch.float32, device=device)
        entropies = torch.empty(rows, dtype=torch.float32, device=device) if return_entropy else None
        expected = torch.empty(rows, dtype=torch.float32, device=device) if return_entropy else None
        w_dtype = weight.dtype
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            h = hidden[start:stop]
            if h.dtype != w_dtype:
                h = h.to(w_dtype)
            logits = F.linear(h, weight, bias)
            if logits.dtype != torch.float32:
                logits = logits.float()
            if temperature != 1.0:
                logits.div_(temperature)
            if valid_cols < local_vocab:
                logits[:, valid_cols:] = float('-inf')
            local_max = logits.max(dim=-1).values
            if tp_size > 1:
                dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=tp_group)

            target = labels[start:stop]
            local_target = target - vocab_start
            in_shard = (local_target >= 0) & (local_target < valid_cols)
            safe_idx = local_target.clamp(0, max(local_vocab - 1, 0))
            selected = logits.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
            selected = torch.where(in_shard, selected, torch.zeros_like(selected))

            if return_entropy:
                exp_logits = torch.exp(logits - local_max.unsqueeze(-1))
            else:
                # Reuse the logits buffer for exp(logits - max): halves the fp32 tile footprint.
                logits.sub_(local_max.unsqueeze(-1)).exp_()
                exp_logits = logits
            local_sum = exp_logits.sum(dim=-1)

            if tp_size > 1:
                packed = torch.stack((selected, local_sum), dim=-1)
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=tp_group)
                selected, sum_exp = packed[:, 0], packed[:, 1]
            else:
                sum_exp = local_sum
            log_norm_chunk = local_max + torch.log(sum_exp)
            logps[start:stop] = selected - log_norm_chunk
            log_norm[start:stop] = log_norm_chunk

            if return_entropy:
                if valid_cols < local_vocab:
                    exp_logits[:, valid_cols:] = 0
                    logits[:, valid_cols:] = 0
                probs = exp_logits.div_(sum_exp.unsqueeze(-1))
                expected_chunk = (probs * logits).sum(dim=-1)
                if tp_size > 1:
                    dist.all_reduce(expected_chunk, op=dist.ReduceOp.SUM, group=tp_group)
                expected[start:stop] = expected_chunk
                entropies[start:stop] = log_norm_chunk - expected_chunk

        ctx.save_for_backward(hidden, weight, bias, labels, log_norm, expected)
        ctx.temperature = temperature
        ctx.return_entropy = return_entropy
        ctx.chunk_rows = chunk_rows
        ctx.tp_group = tp_group
        ctx.tp_size = tp_size
        ctx.vocab_start = vocab_start
        ctx.valid_cols = valid_cols
        if return_entropy:
            return logps, entropies
        return logps

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logps, grad_entropy=None):
        hidden, weight, bias, labels, log_norm, expected = ctx.saved_tensors
        temperature = ctx.temperature
        return_entropy = ctx.return_entropy
        chunk_rows = ctx.chunk_rows
        tp_group = ctx.tp_group
        tp_size = ctx.tp_size
        vocab_start = ctx.vocab_start
        valid_cols = ctx.valid_cols
        local_vocab = weight.shape[0]
        rows = hidden.shape[0]
        w_dtype = weight.dtype
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        dx = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device) if need_hidden else None
        # Accumulate in the weight dtype to match the dense baseline's gradient buffer footprint;
        # measured bf16 relative error is set by chunk GEMM tiling (~0.4%) and is flat in chunk count.
        dw = torch.zeros_like(weight) if need_weight else None
        db = torch.zeros(
            bias.shape, dtype=torch.float32, device=bias.device) if (need_bias and bias is not None) else None
        use_entropy_grad = return_entropy and grad_entropy is not None

        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            h = hidden[start:stop]
            if h.dtype != w_dtype:
                h = h.to(w_dtype)
            logits = F.linear(h, weight, bias).float()
            if temperature != 1.0:
                logits /= temperature
            if valid_cols < local_vocab:
                logits[:, valid_cols:] = float('-inf')

            if use_entropy_grad:
                probs = torch.exp(logits - log_norm[start:stop].unsqueeze(-1))
                if valid_cols < local_vocab:
                    probs[:, valid_cols:] = 0
                dlogits = None
                if grad_logps is not None:
                    g = grad_logps[start:stop].to(torch.float32)
                    dlogits = -probs * g.unsqueeze(-1)
                    local_target = labels[start:stop] - vocab_start
                    in_shard = (local_target >= 0) & (local_target < valid_cols)
                    safe_idx = local_target.clamp(0, max(local_vocab - 1, 0))
                    dlogits.scatter_add_(1, safe_idx.unsqueeze(1), (g * in_shard.to(g.dtype)).unsqueeze(1))
                gh = grad_entropy[start:stop].to(torch.float32)
                if dlogits is None:
                    dlogits = torch.zeros_like(probs)
                if valid_cols < local_vocab:
                    logits[:, valid_cols:] = 0
                dlogits.add_(probs * (gh.unsqueeze(-1) * (expected[start:stop].unsqueeze(-1) - logits)))
            elif grad_logps is not None:
                # Reuse the logits buffer as probs, then as dlogits (one fp32 tile total).
                logits.sub_(log_norm[start:stop].unsqueeze(-1)).exp_()
                probs = logits
                if valid_cols < local_vocab:
                    probs[:, valid_cols:] = 0
                g = grad_logps[start:stop].to(torch.float32)
                probs.mul_(-g.unsqueeze(-1))
                dlogits = probs
                local_target = labels[start:stop] - vocab_start
                in_shard = (local_target >= 0) & (local_target < valid_cols)
                safe_idx = local_target.clamp(0, max(local_vocab - 1, 0))
                dlogits.scatter_add_(1, safe_idx.unsqueeze(1), (g * in_shard.to(g.dtype)).unsqueeze(1))
            else:
                continue
            if temperature != 1.0:
                dlogits.div_(temperature)
            dl = dlogits.to(w_dtype)
            if dx is not None:
                dx[start:stop].add_(torch.mm(dl, weight).float())
            if dw is not None:
                dw.add_(torch.mm(dl.t(), h))
            if db is not None:
                db.add_(dlogits.sum(dim=0))

        if dx is not None:
            if tp_size > 1:
                dist.all_reduce(dx, op=dist.ReduceOp.SUM, group=tp_group)
            dx = dx.to(hidden.dtype)
        if db is not None:
            db = db.to(bias.dtype)
        grad_bias = db if (bias is not None and bias.requires_grad) else None
        return dx, dw, grad_bias, None, None, None, None, None, None, None, None


def chunked_fused_linear_selective_log_softmax(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 1.0,
    return_entropy: bool = False,
    *,
    bias: torch.Tensor | None = None,
    chunk_rows: int | None = None,
    tp_group=None,
    vocab_size: int | None = None,
):
    """Token-chunked fused linear projection + selective log-softmax / entropy.

    Args:
        x: Hidden states ``[..., H]`` (flattened internally).
        weight: Projection weight ``[V_local, H]``, the rank-local vocab shard under TP.
        targets: Label ids with the same leading shape as ``x``; ``-100`` is replaced by 0
            before calling this function by the model glue.
        temperature: Softmax temperature applied to the logits.
        return_entropy: Also return per-token entropy ``logsumexp - E_p[z]``.
        bias: Optional additive projection bias ``[V_local]``.
        chunk_rows: Token rows per forward/backward tile (default from env / 128 MiB budget).
        tp_group: Vocab-parallel process group (weight sharded along dim 0), or None.
        vocab_size: True vocabulary size when the padded projection is wider, or None = full width.

    Returns:
        ``logps`` (float32) or ``(logps, entropies)`` when ``return_entropy`` is True, with the
        leading shape of ``targets``.

    Note:
        Forward values are fp32. Hidden gradients are fp32-accumulated; weight/bias gradients
        accumulate in the weight/bias dtype and can differ from a single dense-output GEMM by
        O(dtype epsilon) under bf16/fp16 (see module docstring).
    """
    if x.dim() < 2 or weight.dim() != 2:
        raise ValueError(f'x must be at least 2D and weight 2D, got {tuple(x.shape)} and {tuple(weight.shape)}')
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f'hidden dimensions do not match: {x.shape[-1]} and {weight.shape[1]}')
    if targets.shape != x.shape[:-1]:
        raise ValueError(f'targets must have shape {tuple(x.shape[:-1])}, got {tuple(targets.shape)}')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f'temperature must be finite and positive, got {temperature!r}')
    if x.device != weight.device or x.device != targets.device:
        raise ValueError('x, weight and targets must be on the same device')
    if bias is not None and (bias.shape != (weight.shape[0], ) or bias.device != weight.device):
        raise ValueError(f'bias must have shape ({weight.shape[0]},) on {weight.device}')
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f'unsupported hidden dtype: {x.dtype}')
    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f'unsupported weight dtype: {weight.dtype}')
    if targets.numel() and targets.dtype.is_floating_point:
        raise ValueError('targets must be an integer tensor')

    orig_shape = targets.shape
    rows = x.reshape(-1, x.shape[-1])
    labels = targets.reshape(-1).long()
    local_vocab = weight.shape[0]
    tp_size, vocab_start, valid_cols, vocab_size = _tp_info(tp_group, local_vocab, vocab_size)
    if labels.numel():
        lo, hi = int(labels.min().item()), int(labels.max().item())
        if lo < 0 or hi >= vocab_size:
            raise IndexError(f'targets must be within the vocabulary range [0, {vocab_size}), got [{lo}, {hi}]')
    rows_per_chunk = _resolve_chunk_rows(rows.shape[0], local_vocab, chunk_rows)

    if rows.shape[0] == 0:
        logps = torch.empty(orig_shape, dtype=torch.float32, device=x.device)
        if return_entropy:
            return logps, torch.empty_like(logps)
        return logps

    if bias is not None and bias.dtype != weight.dtype:
        bias = bias.to(weight.dtype)
    logps = _ChunkedLinearLogps.apply(rows, weight, bias, labels, float(temperature), bool(return_entropy),
                                      rows_per_chunk, tp_group, vocab_start, valid_cols, vocab_size)
    if return_entropy:
        logps, entropies = logps
        return logps.reshape(orig_shape), entropies.reshape(orig_shape)
    return logps.reshape(orig_shape)

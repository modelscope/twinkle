# Copyright (c) ModelScope Contributors. All rights reserved.
"""Vocabulary-parallel helpers for Megatron-style tensor-parallel logits.

When the vocabulary dimension is sharded across TP ranks, full-vocabulary objectives
(log_softmax, KL/JSD, cross entropy) can still be computed on the local shard by
reducing only the scalar normalizers / partial sums across the TP group. This avoids
materialising the full ``[..., V]`` logits tensor.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from typing import Any


class VocabParallelRow:
    """One response row whose logits are kept as one shard per TP rank."""

    def __init__(self, shards: list[Any]) -> None:
        self.shards = tuple(shards)

    @property
    def tp_size(self) -> int:
        return len(self.shards)

    def local(self, tp_rank: int) -> Any:
        if tp_rank < 0 or tp_rank >= len(self.shards):
            raise ValueError(f'vocab-parallel row has {len(self.shards)} shards, cannot select TP rank {tp_rank}.')
        return self.shards[tp_rank]

    def refs(self):
        from twinkle.utils.ipc import CudaIpcRef

        return [shard for shard in self.shards if isinstance(shard, CudaIpcRef)]

    def release(self) -> None:
        refs = self.refs()
        if refs:
            from twinkle.utils.ipc import release_cuda_ipc_refs

            release_cuda_ipc_refs(refs)

    def materialize_all(self, *, device=None, dtype=None, release: bool = True):
        """Materialize every shard, concatenate along vocab, and release the IPC refs."""
        from twinkle.utils.ipc import _materialize_transport_value, release_cuda_ipc_refs

        refs = self.refs()
        try:
            shards = [
                _materialize_transport_value(shard, device=device, dtype=dtype, materialize_vocab_rows=True)
                for shard in self.shards
            ]
        finally:
            if release:
                release_cuda_ipc_refs(refs)
        shards = [shard if torch.is_tensor(shard) else torch.as_tensor(shard) for shard in shards]
        if not shards:
            return torch.empty((0, ), device=device)
        result = shards[0] if len(shards) == 1 else torch.cat(shards, dim=-1)
        if dtype is not None and result.dtype != dtype:
            result = result.to(dtype=dtype)
        return result


def vocab_parallel_context():
    """Return ``(group, rank, size)`` for the active Megatron TP vocab shards."""
    try:
        from megatron.core import parallel_state as mpu

        size = mpu.get_tensor_model_parallel_world_size()
        if size > 1:
            return mpu.get_tensor_model_parallel_group(), mpu.get_tensor_model_parallel_rank(), size
    except (ImportError, AssertionError, OSError, AttributeError):
        pass
    return None, 0, 1


class _AllReduceAcrossVocabShards(torch.autograd.Function):
    """Differentiable all-reduce for the global softmax normalizer."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        value = tensor.clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
        return value

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.contiguous().clone()
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_output, None


def _low_precision(logits) -> bool:
    return logits.dtype in (torch.float16, torch.bfloat16)


def _vocab_parallel_log_softmax_fp32(logits):
    group, _, size = vocab_parallel_context()
    if size <= 1:
        return F.log_softmax(logits, dim=-1)

    compute = logits.float() if _low_precision(logits) else logits
    with torch.no_grad():
        logits_max = compute.max(dim=-1, keepdim=True)[0]
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
    exp_logits = torch.exp(compute - logits_max)
    sum_exp = _AllReduceAcrossVocabShards.apply(exp_logits.sum(dim=-1, keepdim=True), group)
    return compute - logits_max - torch.log(sum_exp)


def vocab_parallel_log_softmax(logits):
    """Compute log_softmax over the full vocabulary from TP-sharded logits."""
    group, _, size = vocab_parallel_context()
    if size <= 1:
        return F.log_softmax(logits, dim=-1)
    result = _vocab_parallel_log_softmax_fp32(logits)
    return result.to(logits.dtype) if result.dtype != logits.dtype else result


def vocab_parallel_gather_logits(logits, indices):
    """Gather global-vocabulary indices from TP-sharded logits."""
    group, rank, size = vocab_parallel_context()
    if size <= 1:
        return torch.gather(logits, dim=-1, index=indices)
    local_vocab = logits.size(-1)
    start = rank * local_vocab
    in_range = (indices >= start) & (indices < start + local_vocab)
    local_indices = (indices - start).clamp(0, local_vocab - 1)
    gathered = torch.gather(logits, dim=-1, index=local_indices)
    gathered = gathered.masked_fill(~in_range, float('-inf'))
    gathered_for_reduce = gathered.detach().clone()
    dist.all_reduce(gathered_for_reduce, op=dist.ReduceOp.MAX, group=group)
    return torch.where(in_range, gathered, gathered_for_reduce)


def vocab_parallel_topk(logits, k: int):
    """Global top-k over TP-sharded logits, returning values and global token indices."""
    group, rank, size = vocab_parallel_context()
    if size <= 1:
        return torch.topk(logits, k=k, dim=-1)
    local_vocab = logits.size(-1)
    local_k = min(k, local_vocab)
    local_vals, local_ids = torch.topk(logits, k=local_k, dim=-1)
    local_ids = local_ids + rank * local_vocab
    gathered_vals = [torch.empty_like(local_vals) for _ in range(size)]
    gathered_ids = [torch.empty_like(local_ids) for _ in range(size)]
    dist.all_gather(gathered_vals, local_vals, group=group)
    dist.all_gather(gathered_ids, local_ids, group=group)
    all_vals = torch.cat(gathered_vals, dim=-1)
    all_ids = torch.cat(gathered_ids, dim=-1)
    values, selection = torch.topk(all_vals, k=k, dim=-1)
    indices = torch.gather(all_ids, -1, selection)
    return values, indices


def vocab_parallel_cross_entropy(labels, logits, ignore_index: int = -100):
    """Mean cross entropy over the full vocabulary from TP-sharded logits.

    Unlike ``F.cross_entropy(..., reduction='mean')``:
    - labels greater than or equal to the full vocabulary size contribute zero loss instead of raising;
    - a batch with only ``ignore_index`` labels returns a zero scalar instead of NaN.
    """
    group, rank, size = vocab_parallel_context()
    if size <= 1:
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=ignore_index, reduction='mean')

    log_probs = _vocab_parallel_log_softmax_fp32(logits)
    flat_labels = labels.reshape(-1)
    valid = flat_labels != ignore_index
    safe_labels = flat_labels.masked_fill(~valid, 0)
    local_vocab = logits.shape[-1]
    start = rank * local_vocab
    in_range = (safe_labels >= start) & (safe_labels < start + local_vocab)
    local_idx = (safe_labels - start).clamp(0, local_vocab - 1)
    gathered = log_probs.reshape(-1, local_vocab).gather(-1, local_idx.unsqueeze(-1)).squeeze(-1)
    local_nll = (-gathered * (valid & in_range).float()).sum()
    total = local_nll.detach().clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
    normalized = (local_nll + (total - local_nll.detach())) / valid.sum().float().clamp(min=1)
    return normalized.to(logits.dtype) if _low_precision(logits) else normalized

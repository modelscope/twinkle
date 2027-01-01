# Copyright (c) ModelScope Contributors. All rights reserved.

import functools
import os
import socket
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Union

from .framework import Torch
from .network import is_valid_ipv6_address
from .utils import has_signature_parameter

if TYPE_CHECKING:
    import torch


def to_device(data: Any, device: Union[str, 'torch.device', int], non_blocking: bool = False) -> Any:
    """Move inputs to a device"""
    import torch
    if isinstance(data, Mapping):
        return type(data)({k: to_device(v, device, non_blocking) for k, v in data.items()})
    elif isinstance(data, (tuple, list)):
        return type(data)(to_device(v, device, non_blocking) for v in data)
    elif isinstance(data, torch.Tensor):
        return data.to(device=device, non_blocking=non_blocking)
    else:
        return data


def set_expandable_segments(enable: bool) -> bool:
    """Switch THIS process's PyTorch CUDA caching allocator to expandable segments.

    Only the allocator setting is touched, never ``PYTORCH_CUDA_ALLOC_CONF``: vLLM refuses that
    env var when a KV connector is configured, and ray actors inherit the driver's environment.
    Returns False when the running torch has no switch (no GPU, or no private setting API).
    """
    import torch

    if not Torch.is_gpu_available() or not hasattr(torch.cuda, 'memory') or \
            not hasattr(torch.cuda.memory, '_set_allocator_settings'):
        return False
    torch.cuda.memory._set_allocator_settings(f'expandable_segments:{bool(enable)}')
    return True


def enable_expandable_segments_if_requested() -> None:
    """Enable expandable segments only when the process explicitly opts in.

    Packing / padding-free runs allocate a differently shaped activation set per micro-batch; the
    default allocator caches one block per shape and only releases them at ``empty_cache``, so the
    peaks of a whole GA window stack up. Expandable segments remap pages inside one virtual range
    and reuse them across shapes. Numerics are untouched.

    This is process-wide and CUDA IPC handles from expandable segments require ``pidfd_getfd``,
    which restricted containers deny. Keep it off by default so colocated weight sync keeps working;
    set ``TWINKLE_ENABLE_EXPANDABLE_SEGMENTS=1`` only when that tradeoff is acceptable. A user-set
    ``PYTORCH_CUDA_ALLOC_CONF`` always wins.
    """
    requested = os.environ.get('TWINKLE_ENABLE_EXPANDABLE_SEGMENTS', '').strip().lower() in ('1', 'true', 'yes', 'on')
    if not requested or os.environ.get('PYTORCH_CUDA_ALLOC_CONF'):
        return
    from twinkle import get_logger

    if set_expandable_segments(True):
        get_logger().info('CUDA caching allocator: expandable_segments enabled by '
                          'TWINKLE_ENABLE_EXPANDABLE_SEGMENTS (set PYTORCH_CUDA_ALLOC_CONF to override).')


def clone_state_dict_to_cpu(state_dict: Mapping[str, Any]) -> dict:
    cloned = {}
    for key, value in state_dict.items():
        if hasattr(value, 'detach'):
            cloned[key] = value.detach().cpu().clone()
        else:
            cloned[key] = value
    return cloned


def values_agree(existing, row_values) -> bool:
    """Compare an explicit value against per-row values element-wise.

    Row-wise with torch.equal for tensor pairs (bare != on tensors raises on truthiness);
    differing shapes count as disagreement, and a scalar agrees only with a single row.
    """
    import torch
    if torch.is_tensor(existing):
        if existing.dim() == 0 or existing.shape[0] != len(row_values):
            return False
        pairs = zip((existing[i] for i in range(existing.shape[0])), row_values)
    elif isinstance(existing, (list, tuple)):
        if len(existing) != len(row_values):
            return False
        pairs = zip(existing, row_values)
    else:
        return len(row_values) == 1 and bool(existing == row_values[0])
    for left, right in pairs:
        if torch.is_tensor(left) or torch.is_tensor(right):
            left_t = torch.as_tensor(left)
            right_t = torch.as_tensor(right)
            if left_t.shape != right_t.shape or not torch.equal(left_t, right_t):
                return False
        elif left != right:
            return False
    return True


def pad_sequence_to_length(
    tensor: 'torch.Tensor',
    max_seq_len: int,
    pad_value: float = 0.0,
    left_pad: bool = False,
) -> 'torch.Tensor':
    """
    Pad a 2D tensor in the last dimension to max_seq_len.

    Args:
        tensor: Input tensor of shape [batch, seq_len]
        max_seq_len: Target sequence length
        pad_value: Value to use for padding
        left_pad: If True, pad on the left; otherwise pad on the right

    Returns:
        Padded tensor of shape [batch, max_seq_len]
    """
    import torch.nn.functional as F
    if tensor.shape[-1] >= max_seq_len:
        return tensor
    pad_len = max_seq_len - tensor.shape[-1]
    # F.pad uses (left, right) for last dim
    pad_tuple = (pad_len, 0) if left_pad else (0, pad_len)
    return F.pad(tensor, pad_tuple, mode='constant', value=pad_value)


_CHUNKED_SELECTIVE_LOG_SOFTMAX = None
_CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX = None


@functools.lru_cache(maxsize=1)
def _flash_cross_entropy():
    try:
        from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
    except (ImportError, OSError):
        return None
    from twinkle import get_logger

    get_logger().info('Using FlashAttention CE for accelerator selective_log_softmax '
                      '(FP32 logps, out-of-place backward).')
    return cross_entropy_loss


def _npu_cross_entropy_log_probs(logits, index):
    """Return ``log_softmax(logits) -> gather(index)`` with the Ascend CE op, or ``None`` when the
    installed ``torch_npu`` does not provide the op (the portable path then applies)."""
    try:
        import torch_npu
    except ImportError:
        return None

    cross_entropy = getattr(torch_npu, 'npu_cross_entropy_loss', None)
    if cross_entropy is None:
        return None

    try:
        losses, _, _, _ = cross_entropy(logits, index, None, 'none', -100, 0.0)
    except (RuntimeError, TypeError):
        # Older torch_npu releases expose a different signature.
        return None
    return -losses


def _chunked_selective_log_softmax_function():
    """Lazily build (once, cached) the autograd function used by :func:`selective_log_softmax`."""
    global _CHUNKED_SELECTIVE_LOG_SOFTMAX
    if _CHUNKED_SELECTIVE_LOG_SOFTMAX is not None:
        return _CHUNKED_SELECTIVE_LOG_SOFTMAX
    import torch

    class ChunkedSelectiveLogSoftmax(torch.autograd.Function):
        """One chunk of ``selective_log_softmax`` that recomputes in backward.

        Only the original-dtype chunk and labels are saved, so no full-vocab FP32 copy stays
        resident until backward.
        """

        @staticmethod
        def forward(ctx, logits, labels, compute_dtype, return_entropy):
            chunk = logits.to(compute_dtype)
            logsumexp = torch.logsumexp(chunk, dim=-1)
            selected = torch.gather(chunk, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
            logps = selected - logsumexp
            ctx.save_for_backward(logits, labels, logsumexp)
            ctx.compute_dtype = compute_dtype
            ctx.return_entropy = return_entropy
            if not return_entropy:
                return logps
            probabilities = torch.softmax(chunk, dim=-1)
            return logps, logsumexp - (probabilities * chunk).sum(dim=-1)

        @staticmethod
        def backward(ctx, *grad_outputs):
            logits, labels, logsumexp = ctx.saved_tensors
            compute_dtype = ctx.compute_dtype
            chunk = logits.to(compute_dtype)
            # The native logsumexp derivative is exp(z - lse); softmax(z) rounds differently in fp32,
            # so a reference going through native autograd gets a different gradient.
            probabilities = torch.exp(chunk - logsumexp.unsqueeze(-1))
            grad_logits = torch.zeros_like(chunk)

            grad_logps = grad_outputs[0]
            if grad_logps is not None:
                grad_logps = grad_logps.to(compute_dtype).unsqueeze(-1)
                # d/dz (z[label] - logsumexp(z)) = onehot(label) - softmax(z)
                grad_logits.scatter_add_(dim=-1, index=labels.unsqueeze(-1), src=grad_logps)
                grad_logits.sub_(probabilities * grad_logps)

            if ctx.return_entropy:
                grad_entropy = grad_outputs[1]
                if grad_entropy is not None:
                    grad_entropy = grad_entropy.to(compute_dtype).unsqueeze(-1)
                    # H(z) = logsumexp(z) - sum(softmax(z) * z)
                    # dH/dz = softmax(z) * (E_p[z] - z)
                    soft = torch.softmax(chunk, dim=-1)
                    expected = (soft * chunk).sum(dim=-1, keepdim=True)
                    grad_logits.add_(soft * (grad_entropy * (expected - chunk)))

            return grad_logits.to(logits.dtype), None, None, None

    _CHUNKED_SELECTIVE_LOG_SOFTMAX = ChunkedSelectiveLogSoftmax
    return _CHUNKED_SELECTIVE_LOG_SOFTMAX


def _chunked_vocab_parallel_log_softmax_function():
    """Lazily build (once, cached) the vocab-parallel chunked log_softmax autograd function."""
    global _CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX
    if _CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX is not None:
        return _CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX
    import torch

    class ChunkedVocabParallelLogSoftmax(torch.autograd.Function):
        """One row-chunk of vocab-parallel ``log_softmax -> gather`` that recomputes in backward.

        Only the original-dtype logits chunk and labels are saved (no full-vocab FP32 softmax stays
        resident), bounding forward and backward peak memory at long sequence lengths under TP>1.
        The vocab-shard softmax denominator and the predicted logit are reduced over the TP group,
        matching megatron's fused_vocab_parallel_cross_entropy math (logp = z[label] - logsumexp(z)).
        """

        @staticmethod
        def forward(ctx, logits, labels, tp_group, compute_dtype):
            import torch.distributed as dist
            from megatron.core.tensor_parallel.utils import VocabUtility
            z = logits.to(compute_dtype)
            partition = z.shape[-1]
            vocab_start, vocab_end = VocabUtility.vocab_range_from_per_partition_vocab_size(
                partition, tp_group.rank(), tp_group.size())
            global_max = z.max(dim=-1).values.clone()
            dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
            exp = (z - global_max.unsqueeze(-1)).exp()
            local_sum = exp.sum(dim=-1)
            in_shard = (labels >= vocab_start) & (labels < vocab_end)
            local_idx = (labels - vocab_start).clamp(min=0, max=partition - 1)
            predicted_local = torch.gather(z, dim=-1, index=local_idx.unsqueeze(-1)).squeeze(-1) * in_shard
            # Batch predicted-logit and sum-exp into one SUM all-reduce (megatron-style).
            batched = torch.cat((predicted_local, local_sum))
            dist.all_reduce(batched, op=dist.ReduceOp.SUM, group=tp_group)
            predicted_global, global_sum = torch.split(batched, batched.shape[0] // 2)
            logps = predicted_global - global_max - global_sum.log()
            ctx.save_for_backward(logits, labels)
            ctx.tp_group = tp_group
            ctx.compute_dtype = compute_dtype
            ctx.vocab_start = vocab_start
            ctx.vocab_end = vocab_end
            return logps

        @staticmethod
        def backward(ctx, grad_output):
            import torch.distributed as dist
            logits, labels = ctx.saved_tensors
            compute_dtype = ctx.compute_dtype
            tp_group = ctx.tp_group
            z = logits.to(compute_dtype)
            partition = z.shape[-1]
            global_max = z.max(dim=-1).values.clone()
            dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
            exp = (z - global_max.unsqueeze(-1)).exp()
            global_sum = exp.sum(dim=-1).clone()
            dist.all_reduce(global_sum, op=dist.ReduceOp.SUM, group=tp_group)
            softmax = exp / global_sum.unsqueeze(-1)
            grad = grad_output.to(compute_dtype)
            # d/dz (z[label] - logsumexp(z)) = onehot(label) - softmax(z), restricted to this shard.
            grad_logits = -(softmax * grad.unsqueeze(-1))
            in_shard = (labels >= ctx.vocab_start) & (labels < ctx.vocab_end)
            local_idx = (labels - ctx.vocab_start).clamp(min=0, max=partition - 1)
            grad_logits.scatter_add_(dim=-1, index=local_idx.unsqueeze(-1), src=(grad * in_shard).unsqueeze(-1))
            return grad_logits.to(logits.dtype), None, None, None

    _CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX = ChunkedVocabParallelLogSoftmax
    return _CHUNKED_VOCAB_PARALLEL_LOG_SOFTMAX


def bits_fingerprint(tensor: 'torch.Tensor', block: int = 1 << 24, *, order_sensitive: bool = False) -> List[int]:
    """Two exact integers that change if any element's bits change.

    Raw float bits are reinterpreted as integers and summed (plus squared) modulo 2**64, which is
    order-independent unlike float reductions; blocks bound memory. Non-float32 inputs are widened to
    float32 first (lossless for fp16/bf16; float64 may collapse distinct values).

    ``order_sensitive`` weights every element by its position, so a permutation -- a layout-only
    change whose values are intact -- also changes the fingerprint. The default stays
    order-independent because partition digests compare reordered views; a weight-sync self-check
    must pass ``order_sensitive=True`` or it reports identity for exactly the corruption it exists to
    catch.
    """
    import torch

    numel = tensor.numel()
    if numel == 0:
        return [0, 0]
    source = tensor.detach()
    if source.dtype != torch.float32:
        source = source.to(torch.float32)
    total = 0
    squared = 0
    flat = source.reshape(-1)
    for start in range(0, numel, block):
        bits = flat[start:start + block].view(torch.int32).to(torch.int64)
        if order_sensitive:
            weight = torch.arange(start + 1, start + 1 + bits.numel(), device=bits.device, dtype=torch.int64)
            total += int((bits * weight).sum())
            squared += int((bits * bits * weight * weight).sum())
        else:
            total += int(bits.sum())
            squared += int((bits * bits).sum())
    mask = (1 << 64) - 1
    return [total & mask, squared & mask]


def vocab_parallel_group():
    """The Megatron TP group sharding vocab logits, or None when they are full-vocab."""
    try:
        from megatron.core import parallel_state as mpu
        if mpu.get_tensor_model_parallel_world_size() > 1:
            return mpu.get_tensor_model_parallel_group()
    except (ImportError, AssertionError, OSError):
        pass
    return None


def selective_log_softmax(logits, index, return_entropy: bool = False, vocab_parallel: bool | None = None):
    """
    refer: trl/trainer/utils

    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather.
        return_entropy (`bool`):
            If True, also compute per-token entropy ``H = -sum_v p_v * log p_v`` in the same pass.
        vocab_parallel (`bool`, *optional*):
            True iff ``logits`` are Megatron vocab-parallel shards. None auto-detects from the
            global Megatron TP state; callers holding FULL-vocab logits MUST pass False, or a
            co-resident TP>1 Megatron student would duplicate the vocab and shift every logp
            by -ln(TP size).

    Returns:
        Gathered log probabilities with the shape of ``index``, computed in float32 (float64
        for float64 input) and not narrowed back. With ``return_entropy``, returns
        ``(per_token_logps, per_token_entropy)``.
    """
    import torch

    if vocab_parallel is None:
        vocab_parallel = vocab_parallel_group() is not None
    if vocab_parallel:
        if return_entropy:
            # Under vocab TP, entropy needs extra all-reduces over softmax*logits;
            # not implemented yet — caller should disable entropy_coef under TP>1.
            raise NotImplementedError('selective_log_softmax(return_entropy=True) is not supported '
                                      'under vocab tensor parallelism (TP>1).')
        try:
            # Row-chunked vocab-parallel logps: saves only original-dtype logits and recomputes the
            # softmax in backward, so no full-vocab FP32 tensor stays resident (long-sequence TP>1).
            return _vocab_parallel_selective_log_softmax(logits, index)
        except (ImportError, AssertionError, OSError):
            pass

    vocab_size = logits.shape[-1]
    # FlashAttention CE accumulates in FP32; keep the input intact (in-place backward disabled)
    # since callers may need the logits for another loss. Other cases use the portable path below.
    if (logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16, torch.float32) and not return_entropy
            and logits.stride(-1) == 1 and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get('TWINKLE_DISABLE_FLASH_ATTN_CE', '0') != '1'):
        cross_entropy = _flash_cross_entropy()
        if cross_entropy is not None:
            losses, _ = cross_entropy(logits.reshape(-1, vocab_size), index.reshape(-1), inplace_backward=False)
            return -losses.reshape(index.shape)
    flat_logits = logits.reshape(-1, vocab_size)
    flat_index = index.reshape(-1)
    if (not return_entropy and flat_logits.device.type == 'npu' and flat_logits.dtype == torch.float32
            and flat_logits.numel() <= 2_147_483_647):
        # Ascend's fused CE op replaces the log-softmax + gather round trip for FP32 logps.
        fused_logps = _npu_cross_entropy_log_probs(flat_logits, flat_index.long())
        if fused_logps is not None:
            return fused_logps.reshape(index.shape)
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    element_size = torch.empty((), dtype=compute_dtype).element_size()
    temporary_bytes = 32 << 20 if return_entropy else 64 << 20
    chunk_rows = max(1, temporary_bytes // (vocab_size * element_size))
    chunk_function = _chunked_selective_log_softmax_function()

    logps = []
    entropies = []
    for start in range(0, flat_logits.shape[0], chunk_rows):
        stop = min(start + chunk_rows, flat_logits.shape[0])
        result = chunk_function.apply(
            flat_logits[start:stop],
            flat_index[start:stop],
            compute_dtype,
            return_entropy,
        )
        if return_entropy:
            chunk_logps, chunk_entropies = result
            logps.append(chunk_logps)
            entropies.append(chunk_entropies)
        else:
            logps.append(result)
    per_token_logps = torch.cat(logps).reshape(index.shape)
    if return_entropy:
        return per_token_logps, torch.cat(entropies).reshape(index.shape)
    return per_token_logps


def token_logps_from_logits(logits: 'torch.Tensor',
                            labels: 'torch.Tensor',
                            temperature: float = 1.0,
                            *,
                            return_entropy: bool = False):
    """Masked per-token logps from vocabulary logits with shared temperature/entropy semantics."""
    if logits.shape[:-1] != labels.shape:
        raise ValueError('logits and labels must agree on the batch/sequence shape; got '
                         f'logits={tuple(logits.shape)} labels={tuple(labels.shape)}')
    masked_labels = labels.clone()
    masked_labels[labels == -100] = 0
    if temperature != 1.0:
        logits = logits / temperature
    if return_entropy:
        return selective_log_softmax(logits, masked_labels, return_entropy=True)
    return selective_log_softmax(logits, masked_labels), None


@dataclass(frozen=True)
class ReplayedLogSoftmaxMetadata:
    """Validated, flattened CSR metadata used by sampling replay."""
    token_ids: tuple[int, ...]
    offsets: tuple[int, ...]


def prepare_replayed_selective_log_softmax(
    labels: 'torch.Tensor',
    loss_mask: 'torch.Tensor',
    sampling_masks,
    temperature: float,
    vocab_size: int,
    allow_packed_masks: bool = False,
) -> ReplayedLogSoftmaxMetadata:
    """Align and flatten sampling masks before the model forward.

    When ``allow_packed_masks`` is true, a padding-free batch may concatenate
    multiple logical masks into one tensor row. Their sampler-validated CSR
    rows are flattened in logical-sample order.
    """
    import math
    import torch

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be greater than 0 for sampling replay')
    if not torch.is_tensor(labels) or labels.dim() != 2:
        shape = tuple(labels.shape) if torch.is_tensor(labels) else type(labels)
        raise ValueError(f'labels must have shape [batch, seq_len], got {shape}')
    if loss_mask.shape != labels.shape:
        raise ValueError('loss_mask must have the same shape as labels')
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f'vocab_size must be a positive integer, got {vocab_size!r}')
    if not sampling_masks:
        raise ValueError('sampling mask batch has 0 samples')

    batch_size = labels.shape[0]
    if len(sampling_masks) == batch_size:
        mask_groups = [[sampling_mask] for sampling_mask in sampling_masks]
    elif batch_size == 1 and allow_packed_masks:
        # padding_free/packing collapses multiple logical samples into batch=1.
        mask_groups = [list(sampling_masks)]
    else:
        raise ValueError(f'sampling mask batch has {len(sampling_masks)} samples, expected {batch_size}')

    flat_token_ids = []
    global_offsets = [0]
    for batch_idx, mask_group in enumerate(mask_groups):
        sampled_labels = labels[batch_idx][loss_mask[batch_idx]].tolist()
        parsed_masks = []
        group_rows = 0
        for sampling_mask in mask_group:
            if sampling_mask is None:
                raise ValueError(f'sampling mask is missing for sample {batch_idx}')
            token_ids = [int(token_id) for token_id in sampling_mask.token_ids]
            offsets = [int(offset) for offset in sampling_mask.offsets]
            if (not offsets or offsets[0] != 0 or offsets[-1] != len(token_ids)
                    or any(start >= end for start, end in zip(offsets, offsets[1:]))):
                raise ValueError(f'invalid sampling mask offsets for sample {batch_idx}')
            invalid_token_id = next(
                (token_id for token_id in token_ids if token_id < 0 or token_id >= vocab_size),
                None,
            )
            if invalid_token_id is not None:
                raise ValueError(f'sampling mask token ID {invalid_token_id} is outside vocabulary [0, {vocab_size})')

            base_offset = global_offsets[-1]
            flat_token_ids.extend(token_ids)
            global_offsets.extend(base_offset + offset for offset in offsets[1:])
            group_rows += len(offsets) - 1
            parsed_masks.append((token_ids, offsets))

        num_train_tokens = len(sampled_labels)
        if group_rows != num_train_tokens:
            raise ValueError(f'sampling mask for sample {batch_idx} has {group_rows} rows but '
                             f'{num_train_tokens} training tokens')
        row_idx = 0
        for token_ids, offsets in parsed_masks:
            for start, end in zip(offsets, offsets[1:]):
                sampled_label = sampled_labels[row_idx]
                if sampled_label < 0 or sampled_label >= vocab_size:
                    raise ValueError(f'sampled label {sampled_label} is outside vocabulary [0, {vocab_size})')
                try:
                    token_ids.index(sampled_label, start, end)
                except ValueError as e:
                    raise ValueError(f'sampled label {sampled_label} is absent from sampling mask row {row_idx}') from e
                row_idx += 1

    return ReplayedLogSoftmaxMetadata(tuple(flat_token_ids), tuple(global_offsets))


# Re-normalize trainer logits over each rollout-time top-p/top-k support set, removing the
# sampling/training distribution mismatch in GRPO.
def replayed_selective_log_softmax(
    logits: 'torch.Tensor',
    labels: 'torch.Tensor',
    loss_mask: 'torch.Tensor',
    sampling_masks,
    temperature: float,
    metadata: Optional[ReplayedLogSoftmaxMetadata] = None,
    allow_packed_masks: bool = False,
) -> 'torch.Tensor':
    """Compute selected log probabilities on rollout-time CSR support sets."""
    import torch

    if logits.dim() != 3:
        raise ValueError(f'logits must have shape [batch, seq_len, vocab], got {tuple(logits.shape)}')
    if labels.shape != logits.shape[:2] or loss_mask.shape != labels.shape:
        raise ValueError('labels and loss_mask must match the first two logits dimensions')
    if metadata is None:
        metadata = prepare_replayed_selective_log_softmax(
            labels=labels,
            loss_mask=loss_mask,
            sampling_masks=sampling_masks,
            temperature=temperature,
            vocab_size=logits.shape[-1],
            allow_packed_masks=allow_packed_masks,
        )

    # CSR rows are ordered exactly like the masked training-token positions.
    positions = loss_mask.nonzero(as_tuple=False)
    num_rows = positions.shape[0]
    result = torch.zeros(labels.shape, dtype=torch.float32, device=logits.device)
    if num_rows == 0:
        return result

    offsets_tensor = torch.tensor(metadata.offsets, dtype=torch.long, device=logits.device)
    lengths = offsets_tensor[1:] - offsets_tensor[:-1]
    row_ids = torch.repeat_interleave(
        torch.arange(num_rows, device=logits.device),
        lengths,
    )
    kept_token_ids = torch.tensor(metadata.token_ids, dtype=torch.long, device=logits.device)
    sampled_labels = labels[positions[:, 0], positions[:, 1]].long()

    # Gather only logits retained by the rollout sampler, then normalize per CSR row.
    kept_logits = logits[
        positions[row_ids, 0],
        positions[row_ids, 1],
        kept_token_ids,
    ].float() / temperature
    selected_logits = logits[
        positions[:, 0],
        positions[:, 1],
        sampled_labels,
    ].float() / temperature

    # Use max-shifted log-sum-exp for numerically stable restricted softmax.
    row_max = torch.full(
        (num_rows, ),
        -torch.inf,
        dtype=torch.float32,
        device=logits.device,
    )
    row_max.scatter_reduce_(0, row_ids, kept_logits, reduce='amax', include_self=True)
    row_exp_sums = torch.zeros(num_rows, dtype=torch.float32, device=logits.device)
    row_exp_sums.scatter_add_(0, row_ids, torch.exp(kept_logits - row_max[row_ids]))
    flat_logps = selected_logits - (row_max + torch.log(row_exp_sums))
    result[positions[:, 0], positions[:, 1]] = flat_logps
    return result


def _vocab_parallel_selective_log_softmax(
    logits: 'torch.Tensor',
    index: 'torch.Tensor',
) -> 'torch.Tensor':
    import torch
    from megatron.core import mpu
    tp_group = mpu.get_tensor_model_parallel_group()
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_index = index.reshape(-1)
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    element_size = torch.empty((), dtype=compute_dtype).element_size()
    # Forward holds a FP32 logits copy plus exp simultaneously; bound their sum to 64 MB per chunk.
    temporary_bytes = 64 << 20
    chunk_rows = max(1, temporary_bytes // (2 * vocab_size * element_size))
    chunk_function = _chunked_vocab_parallel_log_softmax_function()
    logps = []
    for start in range(0, flat_logits.shape[0], chunk_rows):
        stop = min(start + chunk_rows, flat_logits.shape[0])
        logps.append(chunk_function.apply(flat_logits[start:stop], flat_index[start:stop], tp_group, compute_dtype))
    return torch.cat(logps).reshape(index.shape)


def stateless_init_process_group(
    master_address: str,
    master_port: int,
    rank: int,
    world_size: int,
    device: Union[int, 'torch.device'] = None,
    backend: str = 'nccl',
    listen_socket: socket.socket = None,
    listen_fd: int = None,
):
    """Create a stateless process group using vLLM's StatelessProcessGroup.

    Independent of torch.distributed's global group; used for data-plane communication
    (NCCL/HCCL) between train processes and vLLM workers.

    Args:
        master_address: The IP address of the master (rank 0).
        master_port: The port of the master.
        rank: The rank of this process.
        world_size: Total number of processes.
        device: The CUDA device to use. If None, uses current device.
        backend: The communication backend ("nccl" or "hccl").
        listen_socket: Optional pre-created listening socket for master (rank 0).
            Ownership is transferred to TCPStore; the Python socket is detached.
        listen_fd: Optional owned listening file descriptor for master (rank 0),
            used when listen_socket is not provided. TCPStore takes ownership.

    Returns:
        PyNcclCommunicator or PyHcclCommunicator instance.
    """
    import torch
    from torch.distributed import TCPStore

    # Platform hook: apply hardware vLLM fixes (e.g. vllm_metax) before any vllm
    # import in this process; no-op on platforms without explicit patches.
    from .platforms import Platform
    Platform.apply_vllm_patch()

    from vllm.distributed.utils import StatelessProcessGroup

    # The platform hook decides both branches: socket-env injection (HCCL's fixed
    # base port collides across jobs) and the py communicator class to hand vLLM.
    if Platform.get_platform().ensures_socket_env():
        # The stateless PG + HCCL path needs the same port policy to avoid worker collisions.
        from .platforms import ensure_hccl_socket_env
        ensure_hccl_socket_env(master_port)
        from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator as Communicator
    else:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator as Communicator

    if device is None:
        device = Torch.get_current_device()

    # Create the stateless process group
    launch_server = rank == 0

    if launch_server and listen_socket is None and listen_fd is None:
        # For master, create a listening socket if not provided
        if is_valid_ipv6_address(master_address):
            listen_socket = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        else:
            listen_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listen_socket.bind((master_address, master_port))
        listen_socket.listen()
    if launch_server and listen_socket is not None:
        # TCPStore adopts this descriptor. Keeping a Python owner can close the
        # listener under its daemon thread and abort the process with POLLNVAL.
        listen_fd = listen_socket.detach()

    try:
        store = TCPStore(
            host_name=master_address,
            port=master_port,
            world_size=world_size,
            is_master=launch_server,
            timeout=timedelta(seconds=300),
            use_libuv=False,  # for compatibility
            master_listen_fd=listen_fd,
        )
    except Exception:
        if launch_server and listen_fd is not None:
            with suppress(OSError):
                socket.close(listen_fd)
        raise

    group_kwargs = dict(rank=rank, world_size=world_size, store=store, data_expiration_seconds=3600)
    # Legacy vLLM requires this field; TCPStore owns the descriptor in both APIs.
    if has_signature_parameter(StatelessProcessGroup, 'socket'):
        group_kwargs['socket'] = None
    pg = StatelessProcessGroup(**group_kwargs)

    communicator = Communicator(pg, device=device)
    return communicator


def ensure_default_process_group(force: bool = False, should_bind_device_id=None) -> bool:
    """Initialise the default torch.distributed process group if nothing has yet.

    The single lazy-init seam owning platform handling (HCCL socket env, device binding,
    unbound-default-PG cleanup). ``force`` inits even at world_size==1;
    ``should_bind_device_id`` (callable taking the backend name) overrides the platform's
    binding decision. Returns True when this call initialised the group.
    """
    import os
    import torch
    import torch.distributed as dist
    from datetime import timedelta

    from .platforms import Platform

    if dist.is_initialized() or not (force or Platform.get_world_size() > 1):
        return False
    if 'RANK' not in os.environ and Platform.get_world_size() == 1:
        # Launcher-less single-process run: env:// rendezvous reads RANK/WORLD_SIZE/MASTER_*
        # from the environment (ignoring the passed args), so stand up a 1-rank job here.
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        from .parallel import find_free_master_port

        os.environ.setdefault('MASTER_PORT', str(find_free_master_port()))
    Torch.set_device()
    backend = Platform.device_backend()
    if Platform.get_platform().ensures_socket_env():
        # Multi-job NPU runs: HCCL default ports collide (bind/listen failures);
        # inject deterministic per-job port ranges before PG init.
        from .platforms import ensure_hccl_socket_env

        ensure_hccl_socket_env(int(os.environ.get('MASTER_PORT', '29500')))
    init_kwargs = {
        'backend': backend,
        'init_method': 'env://',
        'rank': Platform.get_rank(),
        'world_size': Platform.get_world_size(),
        # This PG is created first, so accelerate's timeout never applies; without a long
        # timeout the torch default 600s watchdog kills ranks with slow checkpoint-load I/O skew.
        'timeout': timedelta(seconds=int(os.environ.get('TWINKLE_DIST_TIMEOUT_SECONDS', '7200'))),
    }
    bind = (
        should_bind_device_id(backend)
        if should_bind_device_id is not None else Platform.get_platform().binds_device_id_to_process_group())
    if bind:
        init_kwargs['device_id'] = torch.device(Platform.get_local_device())
    dist.init_process_group(**init_kwargs)
    if Platform.get_platform().requires_unbound_default_pg():
        default_pg = dist.distributed_c10d._get_default_group()
        if getattr(default_pg, 'bound_device_id', None) is not None:
            # A bound device id propagates into later subgroup creation (Gloo DP
            # groups on NPU) or splits a backend cannot perform (XPU); clear it.
            default_pg.bound_device_id = None
    return True


def _representable_pad_value(dtype: 'torch.dtype', pad_value: float) -> float:
    """Clamp *pad_value* into the range *dtype* can actually hold (no-op for float / bool).

    Unsigned dtypes (e.g. uint8 expert indices) cannot represent the -200 default and F.pad
    would raise; pad slots are sliced off by consumers, so the dtype's nearest bound is safe.
    """
    import torch
    try:
        info = torch.iinfo(dtype)
    except TypeError:
        return pad_value
    if info.min <= pad_value <= info.max:
        return pad_value
    return info.min if pad_value < info.min else info.max


def pad_and_stack_tensors(tensors: List['torch.Tensor'], pad_value: float = -200, concat=True) -> 'torch.Tensor':
    import torch
    if not tensors:
        raise ValueError('Empty tensor list')

    if len(tensors) == 1:
        return tensors[0]

    max_ndim = max(t.ndim for t in tensors)
    expanded_tensors = []
    for t in tensors:
        while t.ndim < max_ndim:
            t = t.unsqueeze(0)
        expanded_tensors.append(t)

    # For concat, dim 0 is the join dim; padding it fabricates all-pad_value sample rows (the downstream
    # metric side then skips the whole step on strict equality), so concat aligns dim>=1 only; stack aligns all.
    pad_from = 1 if concat else 0
    max_shape = [max(t.shape[dim] for t in expanded_tensors) for dim in range(max_ndim)]

    padded_tensors = []
    for t in expanded_tensors:
        if all(t.shape[dim] == max_shape[dim] for dim in range(pad_from, max_ndim)):
            padded_tensors.append(t)
        else:
            pad_params = []
            for dim in range(max_ndim - 1, pad_from - 1, -1):
                pad_params.extend([0, max_shape[dim] - t.shape[dim]])
            padded = torch.nn.functional.pad(t, pad_params, value=_representable_pad_value(t.dtype, pad_value))
            padded_tensors.append(padded)

    if concat:
        return torch.cat(padded_tensors, dim=0)
    else:
        return torch.stack(padded_tensors, dim=0)


def gather_cp_load_balanced(
    tensor: 'torch.Tensor',
    cp_group,
    seq_dim: int = 1,
    cu_seqlens: Optional['torch.Tensor'] = None,
    cp_partition_mode: str = 'zigzag',
) -> 'torch.Tensor':
    """All-gather a CP shard along ``seq_dim`` into the full sequence.

    Inverse of :func:`split_cp_inputs`: the shards are put back where
    ``mcore_bridge``'s ``ContextParallelPartition`` says this rank's rows came from.
    ``cu_seqlens`` must be the FULL-sequence cumulative lengths
    (``packed_seq_params.cu_seqlens_q``) for multi-segment packed batches, else the gather is
    scrambled; ``None`` only for the single-segment case. The local rank's slice keeps
    autograd; other ranks' slices are detached.
    """
    import torch
    from mcore_bridge.utils.megatron_utils import ContextParallelPartition, cp_segments
    cp_size = cp_group.size()
    if cp_size <= 1:
        return tensor
    cp_rank = torch.distributed.get_rank(group=cp_group)
    gathered = [torch.empty_like(tensor) for _ in range(cp_size)]
    torch.distributed.all_gather(gathered, tensor.contiguous(), group=cp_group)
    gathered[cp_rank] = tensor
    total = tensor.shape[seq_dim] * cp_size
    return ContextParallelPartition.of(cp_partition_mode).assemble(
        torch.cat(gathered, dim=seq_dim), seq_dim, cp_segments(cu_seqlens, total), total, cp_size)


def split_cp_inputs(
    inputs: 'torch.Tensor',
    cu_seqlens: Optional['torch.Tensor'],
    dim: int,
    cp_size: Optional[int] = None,
    cp_rank: Optional[int] = None,
    cp_partition_mode: str = 'zigzag',
):
    """This rank's shard of a (packed) token column: the one split the data pipeline and the model-side
    re-splits share, laid out by ``mcore_bridge``'s ``ContextParallelPartition``.
    ``cp_size``/``cp_rank`` default to the megatron groups; the data pipeline, which runs before mpu
    is initialised, passes its device mesh values.
    """
    from mcore_bridge import split_cp_inputs as split_cp_rows
    return split_cp_rows(inputs, cu_seqlens, dim, cp_partition_mode, cp_size, cp_rank)


def get_length_grouped_indices(lengths, batch_size, mega_batch_mult=None, generator=None):
    """Indices whose every ``batch_size``-slice holds similar lengths: permute, sort each mega-batch by
    length, and put the longest batch first so an OOD-length batch surfaces early.

    Borrowed from ``transformers.trainer_pt_utils.get_length_grouped_indices`` (Apache-2.0).
    """
    import torch

    # Default for mega_batch_mult: 50 or the number to get 4 megabatches, whichever is smaller.
    if mega_batch_mult is None:
        mega_batch_mult = min(len(lengths) // (batch_size * 4), 50)
        # Just in case, for tiny datasets
        if mega_batch_mult == 0:
            mega_batch_mult = 1

    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = mega_batch_mult * batch_size
    megabatches = [indices[i:i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]

    # Each megabatch is sorted by descending length, so the longest element is its first; swap the two
    # firsts so the megabatch holding the overall longest element comes first.
    megabatch_maximums = [lengths[megabatch[0]] for megabatch in megabatches]
    max_idx = torch.argmax(torch.tensor(megabatch_maximums)).item()
    megabatches[0][0], megabatches[max_idx][0] = megabatches[max_idx][0], megabatches[0][0]

    return [i for megabatch in megabatches for i in megabatch]

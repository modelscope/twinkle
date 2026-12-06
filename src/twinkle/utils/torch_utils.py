# Copyright (c) ModelScope Contributors. All rights reserved.

import functools
import os
import socket
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Union

from .framework import Torch
from .network import find_free_port, is_valid_ipv6_address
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

    A bare ``existing != row_values`` traps on tensors: tensor != list yields an element-wise
    bool tensor whose truthiness raises even when both sides carry identical values. Compare
    row-wise instead, with torch.equal for tensor pairs; differing shapes (e.g. a padded 2D
    value against ragged rows) count as disagreement -- the caller must pass one form. A scalar
    ``existing`` agrees only with a single row.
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
    """Lazily build the autograd function used by :func:`selective_log_softmax`.

    ``torch`` is imported lazily throughout this module, so the ``Function``
    subclass cannot live at module scope. It is built once and cached.
    """
    global _CHUNKED_SELECTIVE_LOG_SOFTMAX
    if _CHUNKED_SELECTIVE_LOG_SOFTMAX is not None:
        return _CHUNKED_SELECTIVE_LOG_SOFTMAX
    import torch

    class ChunkedSelectiveLogSoftmax(torch.autograd.Function):
        """One chunk of ``selective_log_softmax`` that recomputes in backward.

        The wide FP32 upcast is a forward-only temporary: only the original
        dtype chunk and its labels are saved, so no full-vocab FP32 copy of the
        activation stays resident until the backward pass.
        """

        @staticmethod
        def forward(ctx, logits, labels, compute_dtype, return_entropy):
            chunk = logits.to(compute_dtype)
            logsumexp = torch.logsumexp(chunk, dim=-1)
            selected = torch.gather(chunk, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
            logps = selected - logsumexp
            ctx.save_for_backward(logits, labels)
            ctx.compute_dtype = compute_dtype
            ctx.return_entropy = return_entropy
            if not return_entropy:
                return logps
            probabilities = torch.softmax(chunk, dim=-1)
            return logps, logsumexp - (probabilities * chunk).sum(dim=-1)

        @staticmethod
        def backward(ctx, *grad_outputs):
            logits, labels = ctx.saved_tensors
            compute_dtype = ctx.compute_dtype
            chunk = logits.to(compute_dtype)
            probabilities = torch.softmax(chunk, dim=-1)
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
                    expected = (probabilities * chunk).sum(dim=-1, keepdim=True)
                    grad_logits.add_(probabilities * (grad_entropy * (expected - chunk)))

            return grad_logits.to(logits.dtype), None, None, None

    _CHUNKED_SELECTIVE_LOG_SOFTMAX = ChunkedSelectiveLogSoftmax
    return _CHUNKED_SELECTIVE_LOG_SOFTMAX


def bits_fingerprint(tensor: 'torch.Tensor', block: int = 1 << 24) -> List[int]:
    """Two order-independent exact integers that change if any element's bits change.

    Float statistics over a *sample* can only prove a difference exists, never that one is absent.
    Covering every element with exact float reductions instead costs minutes on a billion-element
    tensor, because ``torch.sum`` reduces in parallel and its result then depends on the schedule.

    Reinterpreting the bits as integers removes the trade-off. Integer addition modulo 2**64 is
    commutative and associative, so unlike a float reduction its result does not depend on the order
    torch adds in -- a parallel reduction over a block is bit-exact and reproducible. Summing the raw
    bit patterns catches any change to any element; a difference could still cancel (swapping +a for
    -a leaves the sum unchanged), so a second accumulator over the squared patterns is kept, and
    cancelling in both at once would require a coincidence across billions of elements. Both are exact
    over *every* element, so "equal" here means the tensors are bit-identical, not that a sample
    agreed.

    The tensor is walked in blocks because the int64 view of a multi-billion element tensor would not
    fit in memory; Python integers accumulate the block sums, so the modulus is applied once at the
    end and no precision is lost along the way.

    Only float32 has an exact 4-byte integer reinterpretation, so anything else is widened first.
    That is lossless for the float16 / bfloat16 / float32 a weight or a partition actually carries --
    each is a subset of float32 -- but not for float64, which would collapse distinct values onto one
    fingerprint; widening still covers every element rather than silently skipping the tensor.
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
    for start in range(0, numel, block):
        bits = source[start:start + block].reshape(-1).view(torch.int32).to(torch.int64)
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

    This function is equivalent to the following naive implementation:
    ```python
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather from the log-softmax output.
        return_entropy (`bool`):
            If True, also compute per-token entropy ``H = -sum_v p_v * log p_v`` in the
            same pass (logits are only resident here, so computing entropy at this call
            site avoids materializing a second full-vocab tensor later).
        vocab_parallel (`bool`, *optional*):
            Provenance of ``logits``: True iff they are Megatron vocab-parallel shards
            (one contiguous vocab slice per TP rank). None auto-detects from the GLOBAL
            Megatron TP state, which is only correct when that state belongs to the model
            that produced these logits (e.g. a Megatron student in its own process).
            Callers holding FULL-vocab logits (e.g. TransformersModel, whose DTensor TP
            replicates logits) MUST pass False: a co-resident TP>1 Megatron student would
            otherwise make the auto-detection all-gather full logits into a duplicated
            vocab, shifting every logp by -ln(TP size).

    Returns:
        Gathered log probabilities with the same shape as ``index``. The dtype is
        float32 (float64 for float64 input) whatever the input dtype: the softmax is
        computed wide and the result is not narrowed back, because a peaked row
        reaches log-probs whose bfloat16 ULP is 0.5.
        If ``return_entropy`` is True, returns ``(per_token_logps, per_token_entropy)``.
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
            # clone to avoid modifying the original logits
            return _vocab_parallel_selective_log_softmax(logits.clone(), index)
        except (ImportError, AssertionError, OSError):
            pass

    vocab_size = logits.shape[-1]
    # The FlashAttention CE reduction accumulates in FP32 and returns FP32 logps,
    # including for BF16 inputs. Keep the input intact: callers can still need the
    # logits for another loss, so in-place CE backward is deliberately disabled.
    # Entropy, double precision, deterministic mode and non-accelerator builds
    # retain the portable implementation below.
    if (logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not return_entropy and logits.stride(-1) == 1
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get('TWINKLE_DISABLE_FLASH_ATTN_CE', '0') != '1'):
        cross_entropy = _flash_cross_entropy()
        if cross_entropy is not None:
            losses, _ = cross_entropy(
                logits.reshape(-1, vocab_size), index.reshape(-1), inplace_backward=False)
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


# Re-normalize trainer logits over each rollout-time top-p/top-k support set
# before reading the sampled token's log probability. Replaying the sampler's
# action space removes the sampling/training distribution mismatch in GRPO.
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
    from megatron.core import mpu
    from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy
    tp_group = mpu.get_tensor_model_parallel_group()

    return -fused_vocab_parallel_cross_entropy(logits, index, tp_group)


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

    vLLM provides `StatelessProcessGroup` to create a process group
    without considering the global process group in torch.distributed.
    It is recommended to create `StatelessProcessGroup`, and then initialize
    the data-plane communication (NCCL/HCCL) between external (train processes)
    and vLLM workers.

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
        # fix: Stateless PG + HCCL path needs the same port policy, otherwise workers can still collide.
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

    The single lazy-init seam shared by the model base and any pre-model consumer
    (dataset assembly that must broadcast before a model exists): the platform
    handling -- HCCL socket-env injection for multi-job NPU runs, device-id
    binding, and the unbound-default-PG cleanup -- lives here exactly once.

    ``force`` inits even at world_size==1 (mcore's ``initialize_model_parallel``
    asserts an initialised group; a single-rank torchrun broadcast needs one too).
    ``should_bind_device_id`` overrides the platform's device-binding decision
    for the default PG (callable taking the backend name). Returns True when
    this call initialised the group.
    """
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    from .platforms import Platform

    if dist.is_initialized() or not (force or Platform.get_world_size() > 1):
        return False
    if 'RANK' not in os.environ and Platform.get_world_size() == 1:
        # A launcher-less single-process run (debugpy / notebook) has no RANK/WORLD_SIZE/
        # MASTER_ADDR/MASTER_PORT to inherit, and torch's env:// rendezvous reads those from
        # the environment -- it IGNORES the rank/world_size passed to init_process_group --
        # so stand up a 1-rank job here instead of failing deep inside the rendezvous.
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        os.environ.setdefault('MASTER_PORT', str(find_free_port()))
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
        # Same knob and default as the accelerate strategy's InitProcessGroupKwargs: this PG is
        # created FIRST on the local launcher path, so accelerate's timeout never applies to it
        # (it skips an already-initialized PG). Without it the torch default 600s watchdog kills
        # ranks whose checkpoint-load I/O skew exceeds ten minutes on slow storage.
        'timeout': timedelta(
            seconds=int(os.environ.get('TWINKLE_DIST_TIMEOUT_SECONDS', '7200'))),
    }
    bind = (should_bind_device_id(backend) if should_bind_device_id is not None
            else Platform.get_platform().binds_device_id_to_process_group())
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

    ``pad_and_stack_tensors`` defaults to ``-200``, a sentinel meaningful for the float logps and int64
    labels it usually pads -- both represent it exactly. An unsigned payload cannot: the MoE routing
    RECORD boundary is ``uint8`` expert indices, and ``F.pad(uint8, value=-200)`` raises ``value cannot
    be converted to type uint8_t without overflow``, which breaks collecting the megatron R2 record
    across ranks / micro-batches (the transformers record rides int64, so it never hit this). Those pad
    slots are the sequence tail beyond a row's real length -- the consumer slices it off with
    ``routed[:length]`` -- so their value is never read and the dtype's nearest bound (0 for uint8) is a
    safe stand-in. ``torch.iinfo`` raises ``TypeError`` for float / bool, which keep *pad_value* as-is.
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

    # dim 0 是 concat 的拼接维，torch.cat 本来就不要求它对齐 —— 把它也 pad 到最大值会**凭空造出
    # 不存在的样本行**（例如 dp rank0 收 3 行、rank1 收 2 行时，结果是 3+3=6 行而不是 5 行，多出来
    # 的那行全是 pad_value）。这些假行流进下游后：损失侧 GRPOLoss._pad_and_align_to_batch 靠
    # `data[i] for i in range(batch_size)` 把它们丢掉所以侥幸无害，但指标侧 align_logps_to_mask 是
    # 严格判等，行数一多就整步跳过 ratio/kl/clip（日志里的 `old_logps shape (3, N) does not match
    # logps_mb shape (2, N)` 就是它）。所以 concat 时只对齐 dim>=1，stack 时才需要全维对齐。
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
) -> 'torch.Tensor':
    """All-gather a CP-load-balanced shard along ``seq_dim`` into the full sequence.

    Inverse of :func:`split_cp_inputs`. For each segment, every CP rank ``r`` holds
    chunks ``[r, 2*cp - r - 1]`` of the segment's ``2*cp`` chunks; this routine
    re-scatters those chunks back to their full-sequence positions.

    ``cu_seqlens`` is the **full-sequence** (pre-split) cumulative-sequence-length
    tensor — i.e. ``packed_seq_params.cu_seqlens_q``. Pass it whenever the local
    shard came from a multi-segment packed batch; without it the per-segment chunk
    boundaries cannot be reconstructed and the gathered tensor will be scrambled.
    Pass ``None`` only for the single-segment case (padded ``[B, S]`` rows or
    padding-free with one sequence per microbatch).

    The local rank's slice keeps autograd (``gathered[cp_rank]`` is swapped back
    in after ``all_gather``, which is itself non-differentiable); other ranks'
    slices are detached copies, so backward only produces gradients for the
    local chunk.
    """
    import torch
    cp_size = cp_group.size()
    if cp_size <= 1:
        return tensor
    cp_rank = torch.distributed.get_rank(group=cp_group)
    gathered = [torch.empty_like(tensor) for _ in range(cp_size)]
    torch.distributed.all_gather(gathered, tensor.contiguous(), group=cp_group)
    gathered[cp_rank] = tensor
    seq_local = tensor.shape[seq_dim]
    full_seq = seq_local * cp_size
    out_shape = list(tensor.shape)
    out_shape[seq_dim] = full_seq
    output = tensor.new_empty(*out_shape)

    if cu_seqlens is None or int(cu_seqlens.shape[0]) <= 2:
        seg_bounds = [(0, full_seq)]
    else:
        cu_list = [int(x) for x in cu_seqlens.tolist()]
        seg_bounds = list(zip(cu_list[:-1], cu_list[1:]))

    local_offset = 0
    for s_start, s_end in seg_bounds:
        seg_full_len = s_end - s_start
        seg_chunk_len = seg_full_len // (2 * cp_size)
        seg_local_len = seg_full_len // cp_size
        seg_half_local = seg_local_len // 2
        for j in range(cp_size):
            o = gathered[j]
            rev = 2 * cp_size - j - 1
            front_g = [slice(None)] * tensor.ndim
            back_g = [slice(None)] * tensor.ndim
            front_l = [slice(None)] * tensor.ndim
            back_l = [slice(None)] * tensor.ndim
            front_g[seq_dim] = slice(s_start + j * seg_chunk_len, s_start + (j + 1) * seg_chunk_len)
            back_g[seq_dim] = slice(s_start + rev * seg_chunk_len, s_start + (rev + 1) * seg_chunk_len)
            front_l[seq_dim] = slice(local_offset, local_offset + seg_half_local)
            back_l[seq_dim] = slice(local_offset + seg_half_local, local_offset + seg_local_len)
            output[tuple(front_g)] = o[tuple(front_l)]
            output[tuple(back_g)] = o[tuple(back_l)]
        local_offset += seg_local_len
    return output


def split_cp_inputs(inputs: 'torch.Tensor', cu_seqlens: Optional['torch.Tensor'], dim: int):
    import torch
    from megatron.core import mpu
    if dim < 0:
        dim = (dim + inputs.ndim) % inputs.ndim
    new_inputs = []
    cp_size = mpu.get_context_parallel_world_size()
    cp_rank = mpu.get_context_parallel_rank()
    for i in range(1 if cu_seqlens is None else (cu_seqlens.shape[0] - 1)):
        if cu_seqlens is None:
            val = inputs
        else:
            slices = [slice(None)] * inputs.ndim
            slices[dim] = slice(cu_seqlens[i], cu_seqlens[i + 1])
            val = inputs[tuple(slices)]
        view_shape = (*inputs.shape[:dim], 2 * cp_size, val.shape[dim] // (2 * cp_size), *inputs.shape[dim + 1:])
        val = val.view(view_shape)
        index = torch.tensor([cp_rank, (2 * cp_size - cp_rank - 1)], device=inputs.device, dtype=torch.long)
        val = val.index_select(dim, index)
        view_shape = (*inputs.shape[:dim], -1, *inputs.shape[dim + 1:])
        new_inputs.append(val.view(view_shape))
    return torch.cat(new_inputs, dim=dim)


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
    megabatches = [indices[i: i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]

    # Each megabatch is sorted by descending length, so the longest element is its first; swap the two
    # firsts so the megabatch holding the overall longest element comes first.
    megabatch_maximums = [lengths[megabatch[0]] for megabatch in megabatches]
    max_idx = torch.argmax(torch.tensor(megabatch_maximums)).item()
    megabatches[0][0], megabatches[max_idx][0] = megabatches[max_idx][0], megabatches[0][0]

    return [i for megabatch in megabatches for i in megabatch]

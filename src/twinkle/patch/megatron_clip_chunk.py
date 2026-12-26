# Copyright (c) ModelScope Contributors. All rights reserved.
"""Apply Megatron's fused gradient-clip AND fused-optimizer kernels in chunks.

The fused kernels draw tensor lists from one fixed-size NVTETensor pool (~20321 slots), so a
model with more trainable tensors than the pool holds aborts with "Maximum number of tensors
reached". Both appliers (grad norm / coefficient scale, and FusedAdam's aligned lists) are
chunked here. The L2 norm of a union is the root of the summed squared norms of its parts and
the scale / Adam update are elementwise, so every kernel is exact over chunks (Adam's step
scalar is shared). A multi-list kernel registers ``len(lists) * chunk`` tensors per call, so
the chunk shrinks with the list count to stay under the pool budget.
"""

_PATCHED = False

#: Tensors per fused call for a SINGLE-list kernel (grad norm / scale). Far below the pool's
#: capacity, large enough to keep the launch overhead of a 4B model at one call.
CLIP_CHUNK_SIZE = 8192

#: Total tensor registrations per fused call across ALL lists; a multi-list Adam call divides
#: this budget by the list count (4 lists -> 2048/chunk, 8 -> 1024).
_POOL_BUDGET = 8192


def _chunked_applier(apply_fused, *, l2_norm_op=None):
    """Wrap a ``multi_tensor_applier`` so each fused call stays under the NVTETensor pool budget."""

    def apply_in_chunks(op, noop_flag_buffer, tensor_lists, *args):
        first = tensor_lists[0]
        chunk_size = min(CLIP_CHUNK_SIZE, max(1, _POOL_BUDGET // max(1, len(tensor_lists))))
        if len(first) <= chunk_size:
            return apply_fused(op, noop_flag_buffer, tensor_lists, *args)
        if l2_norm_op is not None and op is l2_norm_op:
            squared = None
            overflow = noop_flag_buffer
            for start in range(0, len(first), chunk_size):
                chunk_norm, overflow = apply_fused(op, noop_flag_buffer, [first[start:start + chunk_size]], *args)
                if chunk_norm is None:
                    continue
                squared = chunk_norm**2 if squared is None else squared + chunk_norm**2
            if squared is None:
                return None, overflow
            return squared.sqrt(), overflow
        result = None
        for start in range(0, len(first), chunk_size):
            chunks = [tensors[start:start + chunk_size] for tensors in tensor_lists]
            result = apply_fused(op, noop_flag_buffer, chunks, *args)
        return result

    return apply_in_chunks


def patch_megatron_clip_chunk() -> None:
    from twinkle import Platform

    # TENPU has no NVTE tensor pool or FusedAdam multi_tensor_applier.
    # Leave both NPU appliers and the patch state untouched.
    if Platform.device_prefix() == 'npu':
        return

    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from megatron.core.optimizer import clip_grads

    clip_grads.multi_tensor_applier = _chunked_applier(
        clip_grads.multi_tensor_applier, l2_norm_op=clip_grads.l2_norm_impl)

    # FusedAdam's update draws from the SAME pool through its own applier import; Adam is
    # elementwise per tensor, so chunking the aligned lists is exact.
    from transformer_engine.pytorch.optimizers import fused_adam

    fused_adam.multi_tensor_applier = _chunked_applier(fused_adam.multi_tensor_applier)

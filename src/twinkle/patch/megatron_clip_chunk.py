# Copyright (c) ModelScope Contributors. All rights reserved.
"""Apply Megatron's fused gradient-clip AND fused-optimizer kernels in chunks.

Megatron's ``get_grad_norm_fp32`` / coefficient scale and Transformer Engine's ``FusedAdam`` update
hand EVERY trainable tensor to a ``multi_tensor_applier`` in one call. The fused kernels draw their
tensor lists from one fixed-size NVTETensor pool (~20321 slots), so a model with more trainable
tensors than the pool holds (35B-A3B MoE with an ``all-linear`` LoRA: ~20800) aborts the first step
with "Maximum number of tensors reached".

Two independent appliers reach that pool:
  * ``megatron.core.optimizer.clip_grads.multi_tensor_applier`` -- the grad L2 norm (one list) and
    the elementwise coefficient scale (one list);
  * ``transformer_engine.pytorch.optimizers.fused_adam.multi_tensor_applier`` -- the Adam update,
    which hands FOUR aligned lists (grad / param / exp_avg / exp_avg_sq; eight for fp8 Adam).

The clip patch alone left the Adam step unchunked, so 35B still aborted inside ``optimizer.step()``.
Both are chunked here. The L2 norm of a union is the root of the summed squared norms of its parts
and the scale / Adam update are elementwise per tensor, so every kernel is exact over chunks (Adam's
step scalar is shared by all chunks). A multi-list kernel registers ``len(lists) * chunk`` tensors
per call, so the chunk shrinks with the list count to keep each call under the pool budget -- the
same per-call budget the (already working) single-list grad-norm chunk uses.
"""

_PATCHED = False

#: Tensors per fused call for a SINGLE-list kernel (grad norm / scale). Far below the pool's
#: capacity, large enough to keep the launch overhead of a 4B model at one call.
CLIP_CHUNK_SIZE = 8192

#: Total tensor registrations kept per fused call, across ALL lists. The single-list grad-norm
#: chunk already runs safely at this budget, so a multi-list Adam call divides it by the list count
#: (4 lists -> 2048/chunk, 8 -> 1024) and stays under the same proven-safe per-call occupancy.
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
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from megatron.core.optimizer import clip_grads

    clip_grads.multi_tensor_applier = _chunked_applier(
        clip_grads.multi_tensor_applier, l2_norm_op=clip_grads.l2_norm_impl)

    # FusedAdam's update draws from the SAME pool through its own applier import; the clip patch
    # never covered it, so a 35B all-linear LoRA still aborted the first Adam step. Adam is
    # elementwise per tensor, so chunking the aligned lists is exact.
    from transformer_engine.pytorch.optimizers import fused_adam

    fused_adam.multi_tensor_applier = _chunked_applier(fused_adam.multi_tensor_applier)

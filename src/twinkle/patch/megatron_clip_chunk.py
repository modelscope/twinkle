# Copyright (c) ModelScope Contributors. All rights reserved.
"""Apply Megatron's fused gradient-clip kernels in chunks.

Megatron's ``get_grad_norm_fp32`` and its coefficient scale hand EVERY gradient tensor to
Transformer Engine's ``multi_tensor_applier`` in one call. The fused kernels draw their tensor
lists from one fixed-size pool, so a model with more trainable tensors than the pool holds
(35B-A3B MoE with an ``all-linear`` LoRA: 20800 against a pool of 20321) aborts the first step
with "Maximum number of tensors reached". The L2 norm of a union is the root of the summed
squared norms of its parts and the scale is elementwise, so both are exact over chunks.
"""

_PATCHED = False

#: Tensors per fused call. Far below the pool's capacity, large enough to keep the launch overhead
#: of a 4B model at one call.
CLIP_CHUNK_SIZE = 8192


def patch_megatron_clip_chunk() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from megatron.core.optimizer import clip_grads

    apply_fused = clip_grads.multi_tensor_applier

    def apply_in_chunks(op, noop_flag_buffer, tensor_lists, *args):
        first = tensor_lists[0]
        if len(first) <= CLIP_CHUNK_SIZE:
            return apply_fused(op, noop_flag_buffer, tensor_lists, *args)
        if op is clip_grads.l2_norm_impl:
            squared = None
            overflow = noop_flag_buffer
            for start in range(0, len(first), CLIP_CHUNK_SIZE):
                chunk_norm, overflow = apply_fused(op, noop_flag_buffer, [first[start:start + CLIP_CHUNK_SIZE]], *args)
                if chunk_norm is None:
                    continue
                squared = chunk_norm**2 if squared is None else squared + chunk_norm**2
            if squared is None:
                return None, overflow
            return squared.sqrt(), overflow
        result = None
        for start in range(0, len(first), CLIP_CHUNK_SIZE):
            chunks = [tensors[start:start + CLIP_CHUNK_SIZE] for tensors in tensor_lists]
            result = apply_fused(op, noop_flag_buffer, chunks, *args)
        return result

    clip_grads.multi_tensor_applier = apply_in_chunks

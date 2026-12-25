# Copyright (c) ModelScope Contributors. All rights reserved.
"""Force megatron's batched pipeline P2P onto the global (WORLD) process group.

``_batched_p2p_ops`` passes global peer ranks with the pipeline sub-group; whether the peer is
read as global or group-local has varied across torch/NCCL versions, deadlocking PP on some
stacks. ``group=None`` routes through WORLD where global == group-local, unambiguous everywhere.

megatron-core >= 0.20 does not need this and the patch self-disables there: sharing one WORLD
communicator with the overlapping DP all-reduces breaks VPP's batched shape exchange.

Usage (persistent, like other global patches)::

    from twinkle.patch import apply_patch
    from twinkle.patch.megatron_p2p import MegatronBatchedP2PGroupPatch
    apply_patch(None, MegatronBatchedP2PGroupPatch())
"""
import inspect

from twinkle.patch import Patch
from twinkle.utils import get_logger

logger = get_logger()

_MARKER = '_twinkle_origin_batched_p2p_ops'
_MARKER_ORDER = '_twinkle_origin_forward_first'
_MARKER_SHAPES = '_twinkle_origin_shapes_forward_first'

# megatron-core resolved the rank-interpretation ambiguity itself at 0.20.
_MIN_MCORE_VERSION_WITH_NATIVE_FIX = (0, 20)


class MegatronBatchedP2PGroupPatch(Patch):
    """Force ``_batched_p2p_ops`` onto the WORLD group to avoid subgroup-P2P PP hangs. Reversible."""

    def __call__(self, module=None, *args, **kwargs):
        from megatron.core.pipeline_parallel import p2p_communication
        if hasattr(p2p_communication, _MARKER):
            return module
        if _mcore_has_native_fix():
            # On >= 0.20 the workaround does more harm (shared WORLD communicator vs overlapping
            # DP all-reduces) than good -- the ambiguity it patched is gone.
            logger.info('Skipping megatron _batched_p2p_ops WORLD-group patch: megatron-core >= 0.20 '
                        'handles the rank semantics natively.')
            return module

        origin = p2p_communication._batched_p2p_ops

        def _batched_p2p_ops(**kw):
            # Peers are global ranks; WORLD makes global == group-local, so the target is unchanged.
            kw['group'] = None
            return origin(**kw)

        setattr(p2p_communication, _MARKER, origin)
        p2p_communication._batched_p2p_ops = _batched_p2p_ops
        logger.info('Patched megatron _batched_p2p_ops to use the WORLD group (pipeline-parallel hang workaround).')
        return module

    def unpatch(self, module=None, *args, **kwargs):
        from megatron.core.pipeline_parallel import p2p_communication
        origin = getattr(p2p_communication, _MARKER, None)
        if origin is not None:
            p2p_communication._batched_p2p_ops = origin
            delattr(p2p_communication, _MARKER)
        return module


def _mcore_has_native_fix() -> bool:
    """Whether the installed megatron-core resolves the P2P rank ambiguity itself."""
    from megatron.core.package_info import __version__

    try:
        parts = tuple(int(p) for p in __version__.split('.')[:2] if p.isdigit())
        return parts >= _MIN_MCORE_VERSION_WITH_NATIVE_FIX
    except (ValueError, TypeError):
        # Unparsable version (dev builds): keep the historical behavior.
        return False


def _batched_p2p_ops_forward_first(
    *,
    tensor_send_prev,
    tensor_recv_prev,
    tensor_send_next,
    tensor_recv_next,
    group,
    prev_pipeline_rank,
    next_pipeline_rank,
):
    """megatron's batched P2P with every forward op posted before every backward op."""
    import torch

    ops = []
    if tensor_send_next is not None:
        ops.append(torch.distributed.P2POp(torch.distributed.isend, tensor_send_next, next_pipeline_rank, group))
    if tensor_recv_prev is not None:
        ops.append(torch.distributed.P2POp(torch.distributed.irecv, tensor_recv_prev, prev_pipeline_rank, group))
    if tensor_send_prev is not None:
        ops.append(torch.distributed.P2POp(torch.distributed.isend, tensor_send_prev, prev_pipeline_rank, group))
    if tensor_recv_next is not None:
        ops.append(torch.distributed.P2POp(torch.distributed.irecv, tensor_recv_next, next_pipeline_rank, group))
    return torch.distributed.batch_isend_irecv(ops) if ops else []


def _communicate_shapes_forward_first(self, tensor_send_next, tensor_send_prev, recv_prev, recv_next):
    """megatron-core < 0.20 ``_communicate_shapes`` posting its shape ops forward-first.

    Same body as the installed one (ring exchange kept, post-wait sync kept); only the op order
    differs.
    """
    import torch

    config = self.config
    recv_prev_shape_tensor = torch.empty((3, ), device=torch.cuda.current_device(), dtype=torch.int64) if recv_prev \
        else None
    recv_next_shape_tensor = torch.empty((3, ), device=torch.cuda.current_device(), dtype=torch.int64) if recv_next \
        else None
    send_prev_shape_tensor = None if tensor_send_prev is None else torch.tensor(
        tensor_send_prev.size(), device=torch.cuda.current_device(), dtype=torch.int64)
    send_next_shape_tensor = None if tensor_send_next is None else torch.tensor(
        tensor_send_next.size(), device=torch.cuda.current_device(), dtype=torch.int64)

    if config.use_ring_exchange_p2p:
        torch.distributed.ring_exchange(
            tensor_send_prev=send_prev_shape_tensor,
            tensor_recv_prev=recv_prev_shape_tensor,
            tensor_send_next=send_next_shape_tensor,
            tensor_recv_next=recv_next_shape_tensor,
            group=self.pp_group,
        )
    else:
        reqs = _batched_p2p_ops_forward_first(
            tensor_send_prev=send_prev_shape_tensor,
            tensor_recv_prev=recv_prev_shape_tensor,
            tensor_send_next=send_next_shape_tensor,
            tensor_recv_next=recv_next_shape_tensor,
            group=self.pp_group,
            prev_pipeline_rank=self.prev_rank,
            next_pipeline_rank=self.next_rank,
        )
        for req in reqs:
            req.wait()
        # Same race guard as the installed implementation: the send buffers are temporaries.
        torch.cuda.synchronize()

    recv_prev_shape = [0, 0, 0] if recv_prev_shape_tensor is None else recv_prev_shape_tensor.tolist()
    recv_next_shape = [0, 0, 0] if recv_next_shape_tensor is None else recv_next_shape_tensor.tolist()
    return recv_prev_shape, recv_next_shape


def _posts_backward_first(source: str, prev_marker: str, next_marker: str) -> bool:
    """Whether ``source`` posts its ``prev`` op (backward direction) before its ``next`` op."""
    i_prev, i_next = source.find(prev_marker), source.find(next_marker)
    return i_prev >= 0 and i_next >= 0 and i_prev < i_next


class MegatronP2PForwardFirstPatch(Patch):
    """Post megatron's batched pipeline P2P ops forward-first on every rank. Reversible.

    With PP=2 the previous and the next pipeline rank are the same peer, and NCCL matches
    point-to-point messages by posting order. The interleaved (VPP) 1F1B schedule reaches steps
    where a rank sends an activation forward AND a gradient backward in one batch. megatron-core
    < 0.20 posts ``send_prev`` (gradient) before ``send_next`` (activation) while the peer posts
    ``recv_prev`` (activation) before ``recv_next`` (gradient): the two messages land in each
    other's buffer. With variable sequence lengths that shows up as the next stage's input
    tensor carrying the gradient's shape (a GDN reshape error in the first linear-attention
    layer); with uniform lengths it is silent data corruption. megatron-core >= 0.20 posts
    forward-first itself (``_communicate_shapes`` goes through ``_batched_p2p_ops`` there), so
    the patch self-disables. Apply before :class:`MegatronBatchedP2PGroupPatch`, which wraps
    ``_batched_p2p_ops`` and must end up wrapping this ordering.
    """

    def __call__(self, module=None, *args, **kwargs):
        from megatron.core.pipeline_parallel import p2p_communication
        if not hasattr(p2p_communication, _MARKER_ORDER):
            source = inspect.getsource(p2p_communication._batched_p2p_ops)
            if _posts_backward_first(source, 'send_prev_op', 'send_next_op'):
                setattr(p2p_communication, _MARKER_ORDER, p2p_communication._batched_p2p_ops)
                p2p_communication._batched_p2p_ops = _batched_p2p_ops_forward_first
                logger.info('Patched megatron _batched_p2p_ops to post forward ops before backward ops '
                            '(PP=2 + VPP message crossing workaround).')
        if not hasattr(p2p_communication.P2PCommunicator, _MARKER_SHAPES):
            shapes = p2p_communication.P2PCommunicator._communicate_shapes
            source = inspect.getsource(shapes)
            # A megatron-core that delegates the shapes to _batched_p2p_ops carries no ops of its own.
            if 'batch_isend_irecv' in source and _posts_backward_first(source, 'send_prev_op', 'send_next_op'):
                setattr(p2p_communication.P2PCommunicator, _MARKER_SHAPES, shapes)
                p2p_communication.P2PCommunicator._communicate_shapes = _communicate_shapes_forward_first
                logger.info(
                    'Patched megatron P2PCommunicator._communicate_shapes to post forward ops before backward ops '
                    '(PP=2 + VPP message crossing workaround).')
        return module

    def unpatch(self, module=None, *args, **kwargs):
        from megatron.core.pipeline_parallel import p2p_communication
        origin = getattr(p2p_communication, _MARKER_ORDER, None)
        if origin is not None:
            p2p_communication._batched_p2p_ops = origin
            delattr(p2p_communication, _MARKER_ORDER)
        origin = getattr(p2p_communication.P2PCommunicator, _MARKER_SHAPES, None)
        if origin is not None:
            p2p_communication.P2PCommunicator._communicate_shapes = origin
            delattr(p2p_communication.P2PCommunicator, _MARKER_SHAPES)
        return module

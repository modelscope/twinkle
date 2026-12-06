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
from twinkle.patch import Patch
from twinkle.utils import get_logger

logger = get_logger()

_MARKER = '_twinkle_origin_batched_p2p_ops'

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

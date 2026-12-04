# Copyright (c) ModelScope Contributors. All rights reserved.
"""mcore ShardedTensor factories for Megatron-FSDP's unevenly sharded DTensors.

mcore's ``get_full_tensor_if_necessary`` gathers a DTensor only when ``mesh_size > global_dim``,
which misses flat-buffer-aligned UNEVEN shards: a LoRA A of 8 rows over 2 ranks can land 8/0, so the
EMPTY local shard is handed to ``ShardedTensor`` (local == global == 0) and the swiglu factory
divides by zero. mcore has no Megatron-FSDP-aware ``sharded_state_dict``; the three factories every
``sharded_state_dict`` walks through are corrected here, installed by the Megatron strategy right
before the first Megatron-FSDP wrap and for that layout only.
"""

_PATCHED = False


def patch_megatron_fsdp_checkpoint() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import sys

    import torch.distributed as dist
    from megatron.core import utils as mc_utils
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    orig = mc_utils.get_full_tensor_if_necessary
    orig_tp = mc_utils.make_tp_sharded_tensor_for_checkpoint
    orig_plain = mc_utils.make_sharded_tensor_for_checkpoint

    def _uneven(tensor):
        """Collective unevenness test: every rank sees every chunk size, so the branch agrees."""
        if not isinstance(tensor, DTensor):
            return False
        for mesh_dim, placement in enumerate(tensor.placements):
            # Megatron-FSDP hands out Shard(0); _StridedShard is not a Shard subclass, so accept
            # both rather than betting on the placement class.
            if not isinstance(placement, (Shard, _StridedShard)):
                continue
            group = tensor.device_mesh.get_group(mesh_dim)
            sizes = [None] * dist.get_world_size(group)
            dist.all_gather_object(sizes, int(tensor.to_local().shape[placement.dim]), group=group)
            if len(set(sizes)) > 1:
                return True
        return False

    def _replicated_full(tensor, key, prepend_offsets, replica_id, **kwargs):
        """Save an unevenly-sharded DTensor as a replicated FULL tensor.

        Both mcore factories assume even FSDP shards: the TP one takes ``_local_tensor`` outright and
        the plain one only gathers when ``mesh_size > global_dim``. An uneven 8/0 split therefore
        yields an empty ShardedTensor. Gathering with mcore's uneven-aware primitive and emitting
        one replica per (tp, dp) rank keeps the true global shape on disk.
        """
        from megatron.core.dist_checkpointing.mapping import ShardedTensor
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import uneven_dtensor_to_full_tensor
        kwargs.pop('tp_group', None)
        kwargs.pop('dp_cp_group', None)
        full = uneven_dtensor_to_full_tensor(tensor)
        return ShardedTensor.from_rank_offsets(
            key, full, *prepend_offsets, replica_id=replica_id,
            prepend_axis_num=len(prepend_offsets), **kwargs)

    def _ranks(kwargs):
        from megatron.core import parallel_state
        tp_rank = mc_utils.get_pg_rank(kwargs.get('tp_group') or parallel_state.get_tensor_model_parallel_group())
        dp_rank = mc_utils.get_pg_rank(
            kwargs.get('dp_cp_group') or parallel_state.get_data_parallel_group(with_context_parallel=True))
        return (0, tp_rank, dp_rank)

    def corrected(tensor):
        if _uneven(tensor):
            from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import uneven_dtensor_to_full_tensor
            return uneven_dtensor_to_full_tensor(tensor)
        return orig(tensor)

    def corrected_tp(tensor, key, tp_axis=0, replica_id=None, prepend_offsets=(), **kwargs):
        if _uneven(tensor):
            return _replicated_full(tensor, key, prepend_offsets, _ranks(kwargs), **kwargs)
        return orig_tp(tensor, key, tp_axis, prepend_offsets=prepend_offsets, replica_id=replica_id, **kwargs)

    def corrected_plain(tensor, key, prepend_offsets=(), replica_id=None, **kwargs):
        if _uneven(tensor):
            return _replicated_full(tensor, key, prepend_offsets, _ranks(kwargs), **kwargs)
        return orig_plain(tensor, key, prepend_offsets=prepend_offsets, replica_id=replica_id, **kwargs)

    mc_utils.get_full_tensor_if_necessary = corrected
    mc_utils.make_tp_sharded_tensor_for_checkpoint = corrected_tp
    mc_utils.make_sharded_tensor_for_checkpoint = corrected_plain
    # Importers that bound the ORIGINAL function object by name at their own import time
    # (mcore's tensor_parallel/layers.py, transformer/utils.py, ... and mcore_bridge's own
    # tuners/npu_lora.py) stay on the even-sharding path unless rebound here.
    replacements = {
        id(orig): corrected,
        id(orig_tp): corrected_tp,
        id(orig_plain): corrected_plain,
    }
    names = ('get_full_tensor_if_necessary', 'make_tp_sharded_tensor_for_checkpoint', 'make_sharded_tensor_for_checkpoint')
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, '__name__', '').startswith(('megatron.', 'mcore_bridge.')):
            continue
        for name in names:
            current = getattr(mod, name, None)
            if id(current) in replacements:
                setattr(mod, name, replacements[id(current)])
    _PATCHED = True

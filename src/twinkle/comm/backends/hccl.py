# Copyright (c) ModelScope Contributors. All rights reserved.
"""HCCL backend: a ``ProcessGroupHCCL`` over its own ``TCPStore``, outside the default world.

Every rank must share the HCCL socket port layout: pass ``socket_env`` whenever any rank may have
pinned one, or ranks with different layouts time out in the group's first collective.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import uuid
from datetime import timedelta

from ..base import Rendezvous, normalize_device
from .base import StoreProcessGroupCommunicator

#: TCPStore key rank 0 publishes this group's communicator name under.
_GROUP_ID_KEY = '__twinkle_hccl_group_id__'


def _group_id(rendezvous: Rendezvous, rank: int, store: dist.Store) -> str:
    """A communicator name that agrees across the group's ranks and is unique per group.

    HCCL's default empty group id makes a second live group in one process fail init; rank 0
    mints a bounded token and peers read it from the store, so the name is identical by construction.
    """
    if rank == 0:
        store.set(_GROUP_ID_KEY, uuid.uuid4().hex)
    token = store.get(_GROUP_ID_KEY).decode()
    return f'{rendezvous.group_name}-{token[:16]}'


def _bind_layout(pg: dist.ProcessGroup, device: torch.device) -> None:
    """Run one tiny collective so the HCCL communicator is really built.

    HCCL builds its communicator and reads the socket layout env on the first collective, not
    in the constructor; this lets the env scope be restored as soon as ``_create`` returns.
    """
    from twinkle.utils.framework import Torch

    probe = torch.zeros(1, device=device)
    options = dist.AllreduceOptions()
    options.reduceOp = dist.ReduceOp.SUM
    pg.allreduce([probe], options).wait()
    Torch.synchronize(device)


class HCCLCommunicator(StoreProcessGroupCommunicator):
    """Device collectives through HCCL. The HCCL communicator is built by the first collective,
    which ``_create`` runs itself so the socket layout can be scoped to it."""

    backend_name = 'hccl'
    #: ``socket_env``: HCCL socket env every rank of this group must share (see module docstring).
    supported_options = frozenset({'socket_env'})

    @classmethod
    def _create(cls,
                rendezvous: Rendezvous,
                rank: int,
                world_size: int,
                device: torch.device,
                *,
                timeout: timedelta,
                socket_env: dict[str, str] | None = None) -> HCCLCommunicator:
        if device.type != 'npu':
            raise ValueError(f'hccl communicator needs an npu device, got {device}')
        try:
            # Registers torch.npu and the HCCL process group type.
            import torch_npu  # noqa: F401
            from torch_npu._C._distributed_c10d import ProcessGroupHCCL
        except ImportError as error:
            raise RuntimeError('hccl communicator needs torch_npu (Ascend PyTorch)') from error
        # 'npu' without an index could not be resolved before torch_npu was imported.
        device = normalize_device(device)

        from twinkle.utils.platforms import hccl_socket_env_scope

        store = cls._tcp_store(rendezvous, rank, world_size, timeout)
        options = ProcessGroupHCCL.Options()
        options._timeout = timeout
        options.is_high_priority_stream = False
        options.group_id = _group_id(rendezvous, rank, store)
        # The layout is applied only for as long as it takes to bind it: leaving it in place would
        # hand this group's ports to the next group built in this process.
        with hccl_socket_env_scope(socket_env, master_port=rendezvous.port):
            pg = ProcessGroupHCCL(dist.PrefixStore(rendezvous.group_name, store), rank, world_size, options)
            _bind_layout(pg, device)
        return cls(rank, world_size, device, store, pg)

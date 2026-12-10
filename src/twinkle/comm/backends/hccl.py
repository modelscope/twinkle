# Copyright (c) ModelScope Contributors. All rights reserved.
"""HCCL backend: a ``ProcessGroupHCCL`` over its own ``TCPStore``, outside the default world.

One rank per device: HCCL refuses two ranks of one group on the same device. Every rank must
share the HCCL socket port layout: pass ``socket_env`` whenever any rank may have pinned one,
or ranks with different layouts time out in the group's first collective.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import uuid
from datetime import timedelta

from ..base import Communicator, ReduceOp, Rendezvous, Work, normalize_device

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


class HCCLCommunicator(Communicator):
    """Device collectives through HCCL. The HCCL communicator is built by the first collective,
    which ``_create`` runs itself so the socket layout can be scoped to it."""

    backend_name = 'hccl'
    #: ``socket_env``: HCCL socket env every rank of this group must share (see module docstring).
    supported_options = frozenset({'socket_env', 'listen_socket'})

    def __init__(self, rank: int, world_size: int, device: torch.device | str, store: dist.Store,
                 pg: dist.ProcessGroup) -> None:
        super().__init__(rank, world_size, device)
        self._store = store
        self._pg = pg

    @property
    def native(self) -> dist.ProcessGroup:
        return self._pg

    @classmethod
    def _create(cls,
                rendezvous: Rendezvous,
                rank: int,
                world_size: int,
                device: torch.device,
                *,
                timeout: timedelta,
                socket_env: dict[str, str] | None = None,
                listen_socket=None) -> HCCLCommunicator:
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

        # The master may already hold the listening socket (see bind_listening_socket): taking its
        # descriptor here removes the window between picking a port and binding it, in which a
        # third process could claim the port.
        listen_fd = listen_socket.detach() if (rank == 0 and listen_socket is not None) else None
        store = dist.TCPStore(
            host_name=rendezvous.host,
            port=rendezvous.port,
            world_size=world_size,
            is_master=rank == 0,
            timeout=timeout,
            wait_for_workers=True,
            master_listen_fd=listen_fd,
        )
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

    @staticmethod
    def _complete(work: Work, async_op: bool) -> Work | None:
        if async_op:
            return work
        # HCCL's wait() orders the caller's current stream after the collective; it does not
        # block the host (that is what synchronize() is for).
        work.wait()
        return None

    def _broadcast(self, tensor: torch.Tensor, src: int, async_op: bool) -> Work | None:
        opts = dist.BroadcastOptions()
        opts.rootRank = src
        return self._complete(self._pg.broadcast([tensor], opts), async_op)

    def _all_reduce(self, tensor: torch.Tensor, op: ReduceOp, async_op: bool) -> Work | None:
        opts = dist.AllreduceOptions()
        opts.reduceOp = getattr(dist.ReduceOp, op.name)
        return self._complete(self._pg.allreduce([tensor], opts), async_op)

    # No _barrier override: ProcessGroupHCCL.barrier() picks its device from the calling thread's
    # current device, which the contract forbids; the base all_reduce barrier uses self.device.

    def _destroy(self) -> None:
        # Let queued collectives drain before the HCCL communicator goes away; the group is not
        # registered with the default world, so destroy_process_group does not apply.
        self.synchronize()
        pg, self._pg, self._store = self._pg, None, None
        if pg is not None and hasattr(pg, 'shutdown'):
            pg.shutdown()

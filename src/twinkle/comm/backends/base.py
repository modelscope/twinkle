# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared shape of the NCCL and HCCL backends: a device process group over its own ``TCPStore``."""
from __future__ import annotations

import torch
import torch.distributed as dist
from datetime import timedelta

from ..base import Communicator, ReduceOp, Rendezvous, Work


class StoreProcessGroupCommunicator(Communicator):
    """A device process group (NCCL / HCCL) over its own ``TCPStore``, outside the default world.

    One rank per device: both backends refuse two ranks of one group on the same device. The
    subclass's ``_create`` builds the group and hands it to :meth:`__init__`; the hooks below only
    forward to it.
    """

    def __init__(self, rank: int, world_size: int, device: torch.device | str, store: dist.Store,
                 pg: dist.ProcessGroup) -> None:
        super().__init__(rank, world_size, device)
        self._store = store
        self._pg = pg

    @property
    def native(self) -> dist.ProcessGroup:
        return self._pg

    @staticmethod
    def _tcp_store(rendezvous: Rendezvous, rank: int, world_size: int, timeout: timedelta) -> dist.TCPStore:
        return dist.TCPStore(
            host_name=rendezvous.host,
            port=rendezvous.port,
            world_size=world_size,
            is_master=rank == 0,
            timeout=timeout,
            wait_for_workers=True,
        )

    @staticmethod
    def _complete(work: Work, async_op: bool) -> Work | None:
        if async_op:
            return work
        # wait() orders the caller's current stream after the collective; it does not block the
        # host (that is what synchronize() is for).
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

    # No _barrier override: the device process groups' barrier() picks its device from the calling
    # thread's current device, which the contract forbids; the base all_reduce barrier uses self.device.

    def _destroy(self) -> None:
        # Let queued collectives drain before the communicator goes away; the group is not
        # registered with the default world, so destroy_process_group does not apply.
        self.synchronize()
        pg, self._pg, self._store = self._pg, None, None
        if pg is not None and hasattr(pg, 'shutdown'):
            pg.shutdown()

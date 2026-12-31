# Copyright (c) ModelScope Contributors. All rights reserved.
"""NCCL backend: a ``ProcessGroupNCCL`` over its own ``TCPStore``, outside the default world."""
from __future__ import annotations

import torch
import torch.distributed as dist
from datetime import timedelta

from ..base import Rendezvous
from .base import StoreProcessGroupCommunicator


class NCCLCommunicator(StoreProcessGroupCommunicator):
    """Device collectives through NCCL. The NCCL communicator is built lazily on the first op."""

    backend_name = 'nccl'

    @classmethod
    def _create(cls, rendezvous: Rendezvous, rank: int, world_size: int, device: torch.device, *,
                timeout: timedelta) -> NCCLCommunicator:
        if device.type != 'cuda':
            raise ValueError(f'nccl communicator needs a cuda device, got {device}')
        if not dist.is_nccl_available():
            raise RuntimeError('this torch build has no NCCL support')
        store = cls._tcp_store(rendezvous, rank, world_size, timeout)
        pg = dist.ProcessGroupNCCL(dist.PrefixStore(rendezvous.group_name, store), rank, world_size, timeout)
        return cls(rank, world_size, device, store, pg)

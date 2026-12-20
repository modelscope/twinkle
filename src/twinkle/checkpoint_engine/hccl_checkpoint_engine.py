# Copyright (c) ModelScope Contributors. All rights reserved.
"""HCCL checkpoint engine for Ascend NPU; the protocol lives in :class:`ReqRepCheckpointEngine`."""

from __future__ import annotations

import torch

from twinkle.comm import Communicator, Rendezvous, create_communicator
from .reqrep_checkpoint_engine import MasterMetadata, ReqRepCheckpointEngine


class HCCLCheckpointEngine(ReqRepCheckpointEngine):
    """HCCL checkpoint engine for Ascend NPU.

    Every rank must join the group with the master's HCCL socket port layout (see ``hccl_env``).
    """

    backend_name = 'hccl'
    device_type = 'npu'
    meta_timeout_env = 'TWINKLE_CKPT_HCCL_META_TIMEOUT_S'
    rebuild_group_default = True

    @staticmethod
    def _current_device() -> int:
        return torch.npu.current_device()

    def _bind_dist_port(self) -> None:
        from twinkle.utils.platforms import ensure_hccl_socket_env, hccl_socket_env

        # Pin the HCCL socket env here and publish what this process actually uses; a stale
        # snapshot would send receivers to ports the trainer never opens.
        ensure_hccl_socket_env(self.dist_port)
        self.hccl_env = hccl_socket_env(self.dist_port)

    def _create_communicator(self, rendezvous: Rendezvous, rank: int, world_size: int,
                             master_metadata: MasterMetadata) -> Communicator:
        return create_communicator(
            rendezvous,
            rank,
            world_size,
            torch.device(self._buffer_device),
            backend='hccl',
            socket_env=master_metadata.hccl_env or None)

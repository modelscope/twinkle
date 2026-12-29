# Copyright (c) ModelScope Contributors. All rights reserved.
"""XCCL-based checkpoint engine for Kunlunxin XPU; the protocol lives in :class:`ReqRepCheckpointEngine`."""

from __future__ import annotations

import torch
from datetime import timedelta

from twinkle.comm import Communicator, Rendezvous, create_communicator
from .reqrep_checkpoint_engine import MasterMetadata, ReqRepCheckpointEngine

#: Building the group costs a store round-trip per rank and, when local device indices
#: collide, a relay socket rendezvous; both need more room than the communicator default.
_GROUP_TIMEOUT = timedelta(seconds=600)


class XCCLCheckpointEngine(ReqRepCheckpointEngine):
    """Full-sync weight transport for Kunlunxin XPU over a standalone XCCL group.

    Owns its group construction instead of reusing the NCCL engine's: a directly built
    ``ProcessGroupNCCL`` deadlocks on XPU when two ranks share a local device index.
    """

    backend_name = 'xccl'
    # torch_xmlir symbol-rewrites torch.cuda onto XPU, so the cards are 'cuda:N'.
    device_type = 'cuda'
    meta_timeout_env = 'TWINKLE_CKPT_XCCL_META_TIMEOUT_S'
    rebuild_group_default = False

    @staticmethod
    def _current_device() -> int:
        return torch.cuda.current_device()

    def _create_communicator(self, rendezvous: Rendezvous, rank: int, world_size: int,
                             master_metadata: MasterMetadata) -> Communicator:
        return create_communicator(
            rendezvous, rank, world_size, torch.device(self._buffer_device), backend='xccl', timeout=_GROUP_TIMEOUT)

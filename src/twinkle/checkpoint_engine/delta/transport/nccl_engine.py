# Copyright (c) ModelScope Contributors. All rights reserved.
"""NCCL transport for the delta pipeline (the pipeline itself lives in :mod:`.pipeline`)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import torch

from ...nccl_checkpoint_engine import MasterMetadata, NCCLCheckpointEngine
from ...zmq_auth import recv_auth_pyobj
from twinkle.utils.network import find_free_port
# Re-exported for callers that import the pipeline internals from this module.
from .pipeline import (  # noqa: F401
    DeltaSyncMixin,
    _bucket_sliced,
    _FlushBucket,
    _FlushPiece,
    _GatherQueue,
    _prodshape,
    _ValuesPiece,
)

logger = logging.getLogger(__name__)


def _record_delta_flush_fp(side, seq, pos_u8, val_u8, rank):
    # Env-gated transport fingerprint (no-op unless TWINKLE_WEIGHT_SYNC_FINGERPRINT). The delta wire
    # carries flushes -- raw uint8 position/value blobs -- not per-param tensors, so send/recv pair by
    # (name, flush occurrence): the k-th __values__ on each side is the k-th flush's weight bytes.
    from twinkle.checkpoint_engine.weight_keys import record_weight_fingerprint
    if pos_u8 is not None:
        record_weight_fingerprint('delta', side, seq, '__positions__', pos_u8, tag=f'rank{rank}')
    record_weight_fingerprint('delta', side, seq, '__values__', val_u8, tag=f'rank{rank}')


class DeltaShardedCheckpointEngine(DeltaSyncMixin, NCCLCheckpointEngine):
    """Sparse delta weight sync over NCCL, diffed on each rank's local shard.

    The transport-agnostic pipeline (``send_weights`` state machine, bucketing,
    gather batching, flush assembly) comes from :class:`DeltaSyncMixin`; this class
    is the NCCL transport: it reuses NCCLCheckpointEngine's group/zmq machinery,
    implements the four transport hooks on top of its communicator and holds the
    rollout-side ``receive_weights``.
    """

    wire_format = "delta_flush"

    def prepare(self) -> MasterMetadata | None:
        if not self._prepared:
            if self.is_master:
                self._start_zmq_server()
                self._nccl_store_host = self.ip
                self._nccl_store_port = find_free_port()
            self._prepared = True
        if self.is_master:
            return MasterMetadata(self.ip, self.listen_port, self._nccl_store_host, self._nccl_store_port,
                                  auth_key=self.auth_key)
        return None

    def close(self):
        self.rebuild_group = True
        self.finalize()

    def _broadcast(self, tensor):
        self._group_broadcast(tensor)

    # ---- transport hooks ----
    @property
    def _wire_device(self):
        return "cuda"

    def _broadcast_flush(self, pos_u8, val_u8) -> None:
        seq = getattr(self, '_delta_fp_send_seq', 0)
        _record_delta_flush_fp('send', seq, pos_u8, val_u8, self.rank)
        self._delta_fp_send_seq = seq + 1
        if pos_u8 is not None:
            self._broadcast(pos_u8)
        self._broadcast(val_u8)

    def _release_after_round(self, phase: str) -> None:
        """NCCL keeps no per-round scratch memory."""

    # ---- rollout worker side ----
    def receive_weights(self, global_steps: int | None = None) -> Iterator[tuple[list[tuple[str, torch.Tensor]], bool]]:
        """Yield delta flushes for the rollout adapter to consume.

        Each ``(named_tensors, is_last)`` item contains a JSON manifest, optional
        int32 position bytes, and patch values. The generator keeps at most one
        received GPU flush live at a time.
        """
        assert self.rank > 0, "Rank 0 should not receive weights."
        applied = 0
        fp_recv_seq = 0
        while True:
            # The subscription rendezvous leaves this socket's queue empty, so the next message
            # is always the manifest; its HMAC is verified before the pickle is loaded.
            self.socket.recv_string()
            meta = recv_auth_pyobj(self.socket, self.auth_key, where='delta.recv.manifest')
            if meta.get("terminal_empty"):
                break

            dense = meta.get("encoding") == "dense"
            val_dtype = getattr(torch, meta["val_dtype"])
            elem = torch.empty(0, dtype=val_dtype).element_size()
            val_u8 = torch.empty(meta["val_numel"] * elem, dtype=torch.uint8, device=self._wire_device)
            if dense:
                pos = None
                self._broadcast(val_u8)
            else:
                pos = torch.empty(meta["pos_numel"], dtype=torch.uint8, device=self._wire_device)
                self._broadcast(pos)
                self._broadcast(val_u8)
            val = val_u8.view(val_dtype)
            spec_bytes = json.dumps(meta["spec"]).encode()
            spec_t = torch.frombuffer(bytearray(spec_bytes), dtype=torch.uint8).to(self._wire_device)
            named = [("__delta_spec__", spec_t), ("__values__", val)]
            if pos is not None:
                named.insert(1, ("__positions__", pos))
            is_last = bool(meta["is_last"])
            _record_delta_flush_fp('recv', fp_recv_seq, pos, val_u8, self.rank)
            fp_recv_seq += 1
            yield named, is_last
            applied += 1
            del pos, val_u8, val, spec_t
            if is_last:
                break
        logger.info("delta recv v=%s flushes=%d (yielded to server adapter)", global_steps, applied)

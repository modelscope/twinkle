# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T3: XCCLCheckpointEngine.finalize tears the channel down ONLY with the group.

Under ``rebuild_group=False`` the channel stays alive for the next sync, so the socket, the ZMQ
context and the communicator must all survive; with ``rebuild_group=True`` they are released.
The stand-ins record calls (the real socket/communicator need a multi-rank XPU group).
"""
from __future__ import annotations

from twinkle.checkpoint_engine.xpu_checkpoint_engine import XCCLCheckpointEngine


class _Recording:

    def __init__(self):
        self.calls = 0

    def close(self):
        self.calls += 1

    term = destroy = close


def _engine(rebuild_group):
    engine = object.__new__(XCCLCheckpointEngine)
    engine.rebuild_group = rebuild_group
    engine.socket = _Recording()
    engine._zmq_ctx = _Recording()
    engine._comm = _Recording()
    return engine


def test_finalize_keeps_the_channel_open_when_the_group_is_reused():
    engine = _engine(rebuild_group=False)
    socket, ctx, comm = engine.socket, engine._zmq_ctx, engine._comm
    engine.finalize()
    assert (socket.calls, ctx.calls, comm.calls) == (0, 0, 0)
    assert engine.socket is socket and engine._zmq_ctx is ctx and engine._comm is comm


def test_finalize_releases_the_channel_with_the_group():
    engine = _engine(rebuild_group=True)
    socket, ctx, comm = engine.socket, engine._zmq_ctx, engine._comm
    engine.finalize()
    assert (socket.calls, ctx.calls, comm.calls) == (1, 1, 1)
    assert engine.socket is None and engine._zmq_ctx is None and engine._comm is None

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from twinkle.checkpoint_engine.xpu_checkpoint_engine import XCCLCheckpointEngine


class _RecordingRelay:

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def _engine(rebuild_group):
    engine = object.__new__(XCCLCheckpointEngine)
    engine.rebuild_group = rebuild_group
    engine._relay = _RecordingRelay()
    engine._pg = object()
    engine._store = object()
    engine.socket = None
    engine._comm = None
    return engine


def test_finalize_keeps_the_relay_open_when_the_group_is_reused():
    engine = _engine(rebuild_group=False)
    relay, pg, store = engine._relay, engine._pg, engine._store
    engine.finalize()
    assert relay.closed == 0
    assert engine._relay is relay
    assert engine._pg is pg and engine._store is store


def test_finalize_closes_the_relay_with_the_group():
    engine = _engine(rebuild_group=True)
    relay = engine._relay
    engine.finalize()
    assert relay.closed == 1
    assert engine._relay is None
    assert engine._pg is None and engine._store is None

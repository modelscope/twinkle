# Copyright (c) ModelScope Contributors. All rights reserved.
"""Timing guards: submit duration is bounded by the inline window + 1s and independent
of task duration; the retrieve poll interval is one shared fixed declaration inside the window.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

ray = pytest.importorskip('ray')

from twinkle_server.lifecycle.poll_config import long_poll_window, retrieve_poll_interval  # noqa: E402
from twinkle_server.state import ServerState                              # noqa: E402
from twinkle_server.config.task_queue import TaskQueueConfig        # noqa: E402
from twinkle_server.task_queue.mixin import TaskQueueMixin          # noqa: E402

_WINDOW = 0.05


class _Harness(TaskQueueMixin):
    def __init__(self) -> None:
        self.state = ServerState()
        self.replica_id = 'test-replica'
        self._init_task_queue(
            TaskQueueConfig(enabled=False, inline_fast_path_timeout=_WINDOW), deployment_name='test')


@pytest.mark.asyncio
async def test_submit_duration_is_bounded_and_task_duration_independent():
    """Submit returns on the window, not on task completion."""
    h = _Harness()

    async def fast():
        return None

    async def slow():
        await asyncio.sleep(5.0)
        return {'loss': 1.0}

    try:
        # Warm up first: the first submit pays ~10s of cold-Ray state-actor/ComputeWorker
        # startup, which is not part of the submit path under test.
        await h.submit_and_peek(lambda: fast(), task_type='warmup')

        started = time.monotonic()
        env = await h.submit_and_peek(lambda: slow(), task_type='forward_backward')
        elapsed = time.monotonic() - started

        # Bounded by the window + 1s even though the task needs 5s.
        assert elapsed < _WINDOW + 1.0, f'submit took {elapsed:.3f}s, expected < {_WINDOW + 1.0}s'
        # 5s task cannot have finished, so the envelope must be non-terminal.
        assert env.status not in ('completed', 'failed', 'cancelled'), env.status
        assert env.result is None and env.error is None
        assert env.request_id
    finally:
        await h.shutdown_task_queue()


def test_poll_interval_satisfies_the_constant_chain():
    interval, window = retrieve_poll_interval(), long_poll_window()
    assert interval > 0, 'a non-positive interval would busy-spin the state backend'
    assert interval < window, 'a single poll step must not exceed the whole window'


def test_both_retrieve_endpoints_share_one_interval_declaration():
    """One declaration point, no endpoint reading os.environ on its own; the interval is FIXED.

    Backoff costs ~22% per step on forward_backward (measured on PPU); if reintroduced it
    needs a ceiling around 0.2s and an explicit decision to pay 2.5x the poll rate.
    """
    import twinkle_server.gateway.tinker_handlers as tinker_h
    import twinkle_server.gateway.twinkle_handlers as twinkle_h
    from twinkle_server.lifecycle import poll_config

    assert not hasattr(poll_config, 'initial_poll_interval'), 'backoff was reverted by measurement'
    assert not hasattr(poll_config, 'max_poll_interval'), 'backoff was reverted by measurement'

    for module in (tinker_h, twinkle_h):
        source = Path(module.__file__).read_text(encoding='utf-8')
        assert 'TWINKLE_POLL_INTERVAL' not in source, f'{module.__name__} reads the env var directly'
        assert 'TWINKLE_LONG_POLL_TIMEOUT' not in source, f'{module.__name__} reads the env var directly'


def test_gateway_guard_warns_once_per_value_not_once_per_request(monkeypatch):
    """The poll-window guard warns once per offending value, not per request (hot path).

    Count on a stub logger: get_logger() sets propagate=False, so caplog never sees records.
    """
    from twinkle_server.lifecycle import poll_config

    class _Counter:
        def __init__(self):
            self.warnings = 0

        def warning(self, *_args, **_kwargs):
            self.warnings += 1

    counter = _Counter()
    monkeypatch.setattr(poll_config, 'logger', counter)
    monkeypatch.setattr(poll_config, '_warned_window', None, raising=False)

    def warnings_while(value: str, calls: int) -> int:
        monkeypatch.setenv('TWINKLE_LONG_POLL_TIMEOUT', value)
        before = counter.warnings
        for _ in range(calls):
            assert poll_config.long_poll_window() == float(value)
        return counter.warnings - before

    assert warnings_while('90', calls=5) == 1, 'an over-the-gateway-limit window must warn exactly once'
    assert warnings_while('90', calls=5) == 0, 'repeats of the same value must stay silent'
    assert warnings_while('120', calls=3) == 1, 'a different offending value must warn again'
    assert warnings_while('30', calls=5) == 0, 'a safe window must never warn'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))

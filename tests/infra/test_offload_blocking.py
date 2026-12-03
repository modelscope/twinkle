# Copyright (c) ModelScope Contributors. All rights reserved.
"""defect88: offload_blocking keeps a blocking sync remote method off the actor's event loop.

Ray makes a class with any ``async def`` an asyncio actor and runs its sync methods ON the
default concurrency-group loop (async_compat.sync_to_async). A long-blocking sync body there
(a weight receive waiting on a transport) monopolizes the loop, so resume_generation in the
weight sync's finally queues forever behind it. remote_function(offload_blocking=True) routes
the call to the method's awaitable companion, which runs the body in a worker thread.

Reverse-controls (flag-off / non-flagged) MUST starve: they prove the offload, not ray default
behavior, is what frees the loop.

A lazy ``offload_blocking`` call leaves a reference nobody reads, and the next call settles the
handle's unread references first (S06). Settling must not wait for that one: its body blocks by
declaration, and the next call is exactly what has to go through (defect88). A failed one still
raises at the next call.
"""
from __future__ import annotations

import concurrent.futures
import threading
import time
from types import SimpleNamespace

import pytest

ray = pytest.importorskip('ray')

import twinkle.infra as infra  # noqa: E402
from twinkle.infra import remote_function  # noqa: E402
from twinkle.infra.continuous_work import _WORKER_ASYNC_PREFIX  # noqa: E402


def _block_forever():
    return concurrent.futures.Future().result()


class _Component:
    async def _async_marker(self):
        return 1

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    def receive_offload(self):
        return _block_forever()

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    def receive_offload_raise(self):
        raise ValueError('offload transport broke')

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=False)
    def receive_noflag(self):
        return _block_forever()

    @remote_function(dispatch='all', lazy_collect=False, offload_blocking=True)
    def receive_value(self):
        return 42

    @remote_function(dispatch='all', lazy_collect=False, offload_blocking=True)
    def receive_raise(self):
        raise ValueError('transport broke')

    @remote_function(dispatch='all', collect='none', lazy_collect=False, timeout=5)
    def resume_generation(self):
        return 'resumed'


for _name in dir(_Component):
    _companion = getattr(getattr(_Component, _name, None), '_worker_async_companion', None)
    if _companion is not None:
        setattr(_Component, _WORKER_ASYNC_PREFIX + _name, _companion)

_Actor = ray.remote(max_concurrency=256)(_Component)


@pytest.fixture(scope='module', autouse=True)
def _ray_and_ray_mode():
    ray.init(address='local', ignore_reinit_error=True, num_cpus=4, include_dashboard=False, logging_level='ERROR')
    prev = infra._mode
    infra._mode = 'ray'
    try:
        yield
    finally:
        infra._mode = prev


def _handle():
    return SimpleNamespace(_actors=[_Actor.remote()], _max_concurrency=None)


def _resume_starved(h):
    """True when the next call does not go through within its own timeout."""
    try:
        _Component.resume_generation(h)
        return False
    except ray.exceptions.GetTimeoutError:
        return True


def _resume_starved_off_thread(h):
    """The flag-off control, off the main thread: its next call never comes back, either because
    the actor's loop is monopolized or because the driver is still waiting on the unread blocking
    call. Either way the call did not go through, which is what the control has to show."""
    outcome = {}

    def run():
        try:
            outcome['starved'] = _resume_starved(h)
        except Exception as exc:  # the actor is killed below: the pending reference fails
            outcome['error'] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_offload_frees_loop():
    h = _handle()
    _Component.receive_offload(h)  # orphan blocks a worker thread, must not block the loop
    time.sleep(2)
    try:
        assert not _resume_starved(h), 'resume starved despite offload_blocking'
    finally:
        ray.kill(h._actors[0], no_restart=True)


def test_reverse_flag_off_starves():
    h = _handle()
    _Component.receive_noflag(h)
    thread, outcome = _resume_starved_off_thread(h)
    try:
        thread.join(8)
        assert thread.is_alive() and 'starved' not in outcome, 'flag-off receive did not starve (control invalid)'
    finally:
        ray.kill(h._actors[0], no_restart=True)


def _wait_until_ready(ref, seconds: float = 60.0) -> None:
    """Block until ``ref`` has its result. A replica's first calls include its cold start (worker
    process + imports), which is not what these tests measure."""
    import ray

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _ = ray.wait([ref], num_returns=1, timeout=1.0)
        if ready:
            return
    raise AssertionError(f'reference {ref} did not settle within {seconds}s')


def test_failed_offload_raises_at_the_next_call():
    h = _handle()
    assert _Component.receive_value(h) == 42  # warm replica: only the failure delivery is under test
    _Component.receive_offload_raise(h)  # nobody reads it
    (ref, ) = h._pending_deferred
    _wait_until_ready(ref)
    try:
        with pytest.raises(ValueError, match='offload transport broke'):
            _Component.resume_generation(h)
    finally:
        ray.kill(h._actors[0], no_restart=True)


def test_offload_outcome_fidelity():
    h = _handle()
    try:
        assert _Component.receive_value(h) == 42
        with pytest.raises(ValueError):
            _Component.receive_raise(h)
    finally:
        ray.kill(h._actors[0], no_restart=True)


def test_local_mode_unchanged():
    prev = infra._mode
    infra._mode = 'local'
    try:
        out = _Component().receive_value()
        assert out == 42 and not hasattr(out, '__await__')
    finally:
        infra._mode = prev
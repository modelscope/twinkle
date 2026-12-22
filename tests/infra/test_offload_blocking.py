# Copyright (c) ModelScope Contributors. All rights reserved.
"""offload_blocking must keep a blocking sync remote method off the asyncio actor's event loop:
the body runs in a worker thread via the method's awaitable companion, and settling unread
references at the next call must not wait on a declared-blocking one (a failed one still raises).
Flag-off / non-flagged reverse controls MUST starve to prove the offload is what frees the loop."""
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


class _DeferredComponent:

    def __init__(self, fail=False):
        self.fail = fail

    @remote_function(dispatch='all', lazy_collect=True, defer_unread=True)
    def deferred_succeed(self):
        return 7

    @remote_function(dispatch='all', lazy_collect=True, defer_unread=True)
    def deferred_fail(self):
        raise ValueError('deferred step failed')

    @remote_function(dispatch='all', lazy_collect=True, defer_unread=True)
    def deferred_maybe_fail(self):
        if self.fail:
            raise ValueError('deferred step failed')
        return 7

    @remote_function(dispatch='all', lazy_collect=True,
                     defer_unread=lambda *args, **kwargs: kwargs.get('defer') is True)
    def deferred_conditional(self, defer=False):
        return 11

    @remote_function(dispatch='all', lazy_collect=False)
    def bump_counter(self):
        self.counter = getattr(self, 'counter', 0) + 1
        return self.counter


_DeferredActor = ray.remote(_DeferredComponent)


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
    """The flag-off control, off the main thread: its next call never comes back (loop monopolized
    or driver waiting on the unread blocking call), which is what the control has to show."""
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


def test_deferred_unread_failure_blocks_the_next_call_before_body():
    h = SimpleNamespace(_actors=[_DeferredActor.remote()], _max_concurrency=None)
    try:
        _DeferredComponent.deferred_succeed(h)
        assert _DeferredComponent.bump_counter(h) == 1
        _DeferredComponent.deferred_fail(h)
        with pytest.raises(ValueError, match='deferred step failed'):
            _DeferredComponent.bump_counter(h)
        # The failed predecessor blocked the body: the next clean call increments 1 -> 2, not 2 -> 3.
        assert _DeferredComponent.bump_counter(h) == 2
    finally:
        ray.kill(h._actors[0], no_restart=True)


def test_deferred_unread_failure_blocks_all_dp_actors_before_body():
    h = SimpleNamespace(
        _actors=[_DeferredActor.remote(fail=True), _DeferredActor.remote(fail=False)],
        _max_concurrency=None)
    try:
        assert _DeferredComponent.bump_counter(h) == [1, 1]
        _DeferredComponent.deferred_maybe_fail(h)
        with pytest.raises(ValueError, match='deferred step failed'):
            _DeferredComponent.bump_counter(h)
        assert _DeferredComponent.bump_counter(h) == [2, 2]
    finally:
        for actor in h._actors:
            ray.kill(actor, no_restart=True)


def test_ready_deferred_dependencies_are_settled_without_read():
    from twinkle.infra.dispatch import _raise_pending_failures

    h = SimpleNamespace(_actors=[_DeferredActor.remote()], _max_concurrency=None)
    try:
        _DeferredComponent.deferred_succeed(h)
        deps = list(h._pending_dependencies)
        ray.wait(deps, num_returns=len(deps), timeout=30, fetch_local=False)
        _raise_pending_failures(h)
        assert h._pending_dependencies == []
    finally:
        ray.kill(h._actors[0], no_restart=True)


def test_defer_unread_callable_selects_per_call():
    h1 = SimpleNamespace(_actors=[_DeferredActor.remote()], _max_concurrency=None)
    h2 = SimpleNamespace(_actors=[_DeferredActor.remote()], _max_concurrency=None)
    try:
        _DeferredComponent.deferred_conditional(h1, defer=False)
        assert not getattr(h1, '_pending_dependencies', None)
        assert getattr(h1, '_pending_refs', None)
        _DeferredComponent.deferred_conditional(h2, defer=True)
        assert getattr(h2, '_pending_dependencies', None)
    finally:
        ray.kill(h1._actors[0], no_restart=True)
        ray.kill(h2._actors[0], no_restart=True)


def test_local_mode_unchanged():
    prev = infra._mode
    infra._mode = 'local'
    try:
        out = _Component().receive_value()
        assert out == 42 and not hasattr(out, '__await__')
    finally:
        infra._mode = prev
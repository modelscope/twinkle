# Copyright (c) ModelScope Contributors. All rights reserved.
"""The next call settles a handle's unread references so a rank that raised is reported
instead of silently trained on."""
from __future__ import annotations

import threading
import time

import pytest

ray = pytest.importorskip('ray')

from twinkle.infra.dispatch import _raise_pending_failures, _track_unread  # noqa: E402


@ray.remote
class _Peer:
    """One rank of a call: it either returns a small record, raises, or never comes back."""

    def ok(self, value: int):
        return value

    def boom(self):
        raise RuntimeError('rank failed inside the collective')

    def late_boom(self, seconds: float):
        time.sleep(seconds)
        raise RuntimeError('rank failed after the driver moved on')

    def stranded(self, seconds: float):
        # What a peer looks like when the rank that raised was its collective partner: the task is
        # still running and its reference will not become ready within any test window.
        time.sleep(seconds)
        return seconds


@pytest.fixture(scope='module', autouse=True)
def _ray_local():
    ray.init(address='local', ignore_reinit_error=True, num_cpus=4, logging_level='ERROR')
    yield


def _handle(*refs):
    handle = type('Handle', (), {})()
    handle._pending_lock = threading.Lock()
    handle._pending_refs = list(refs)
    return handle


def _wait_until_ready(ref, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _ = ray.wait([ref], num_returns=1, timeout=1.0)
        if ready:
            return
    raise AssertionError(f'reference {ref} did not settle within {seconds}s')


def test_failure_raises_while_its_peer_is_stranded():
    stranded, failed = _Peer.remote(), _Peer.remote()
    stuck_ref = stranded.stranded.remote(120.0)
    # The stranded reference is first: settling must not wait for it to become ready.
    handle = _handle(stuck_ref, failed.boom.remote())
    started = time.monotonic()
    with pytest.raises(Exception) as excinfo:
        _raise_pending_failures(handle)
    assert 'rank failed inside the collective' in str(excinfo.value)
    assert time.monotonic() - started < 30
    # The stranded peer's reference is dropped: it would never become ready, and keeping it would
    # block every later call on the handle (a retry of ``save()`` / ``close()``) in this same wait.
    assert handle._pending_refs == []
    # The handle is usable afterwards: the next settle has nothing left to wait for.
    _raise_pending_failures(handle)


def test_clean_unread_references_all_settle():
    one, two = _Peer.remote(), _Peer.remote()
    handle = _handle(one.ok.remote(1), two.ok.remote(2))
    _raise_pending_failures(handle)
    assert handle._pending_refs == []


def test_failure_that_lands_after_submission_still_raises():
    early, late = _Peer.remote(), _Peer.remote()
    handle = _handle(early.ok.remote(0), late.late_boom.remote(0.5))
    with pytest.raises(Exception) as excinfo:
        _raise_pending_failures(handle)
    assert 'rank failed after the driver moved on' in str(excinfo.value)


def test_empty_pending_list_is_a_noop():
    handle = _handle()
    _raise_pending_failures(handle)
    assert handle._pending_refs == []


def test_failed_deferred_dependency_drops_stranded_peers():
    from twinkle.infra.dispatch import _settle_ready_dependencies

    stranded, failed = _Peer.remote(), _Peer.remote()
    stuck_ref = stranded.stranded.remote(120.0)
    failed_ref = failed.boom.remote()
    _wait_until_ready(failed_ref)
    handle = _handle()
    handle._pending_dependencies = [stuck_ref, failed_ref]
    with pytest.raises(Exception, match='rank failed inside the collective'):
        _settle_ready_dependencies(handle)
    assert handle._pending_dependencies == []
    _raise_pending_failures(handle)


def test_await_dependencies_raises_failure_while_peer_is_stranded():
    from twinkle.infra.dispatch import _await_dependencies

    stranded, failed = _Peer.remote(), _Peer.remote()
    stuck_ref = stranded.stranded.remote(120.0)
    failed_ref = failed.boom.remote()
    _wait_until_ready(failed_ref)
    started = time.monotonic()
    with pytest.raises(Exception, match='rank failed inside the collective'):
        _await_dependencies([stuck_ref, failed_ref])
    assert time.monotonic() - started < 30


def test_running_offload_reference_is_kept_and_a_failed_one_raises():
    # The two states an unread offload_blocking call can be in at the next call: still blocked on
    # its sender (kept, never waited for), or already failed (raised here).
    stuck_ref = _Peer.remote().stranded.remote(120.0)
    handle = _handle()
    handle._pending_deferred = [stuck_ref]
    started = time.monotonic()
    _raise_pending_failures(handle)
    assert time.monotonic() - started < 30
    assert handle._pending_deferred == [stuck_ref]

    handle = _handle()
    failed_ref = _Peer.remote().boom.remote()
    _wait_until_ready(failed_ref)  # a replica's cold start is not what the zero-timeout check measures
    handle._pending_deferred = [stuck_ref, failed_ref]
    with pytest.raises(Exception, match='rank failed inside the collective'):
        _raise_pending_failures(handle)
    # The running one outlives the failure beside it, and the reported one is gone: a later call
    # does not raise the same failure again.
    assert handle._pending_deferred == [stuck_ref]
    _raise_pending_failures(handle)
    assert handle._pending_deferred == [stuck_ref]


def test_offload_reference_is_settled_once_the_caller_read_it():
    one = _Peer.remote()
    handle = _handle()
    handle._pending_lock = threading.Lock()
    handle._pending_refs = []
    handle._pending_deferred = []
    lazy = type('Lazy', (), {})()
    _track_unread(handle, [one.ok.remote(1)], lazy, deferred=True)
    assert len(handle._pending_deferred) == 1 and handle._pending_refs == []
    lazy._on_read()
    assert handle._pending_deferred == []
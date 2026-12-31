# Copyright (c) ModelScope Contributors. All rights reserved.
"""An iterable component's class only ever carries the driver iterator pair, which every live handle shares."""
import inspect
import sys

from twinkle import remote_class, remote_function
from twinkle.infra._ray import RayHelper
from twinkle.infra.dispatch import _remote_iterator


def _make_cls():

    @remote_class()
    class Loader:

        @remote_function(dispatch='slice', collect='none')
        def __iter__(self):
            return iter([1, 2])

    return Loader


def _ray_mode(monkeypatch):
    monkeypatch.setattr(sys.modules['twinkle.infra'], '_mode', 'ray')
    monkeypatch.delenv('WORKER_NAME', raising=False)
    monkeypatch.delenv('CLUSTER_NAME', raising=False)


def test_live_handle_keeps_dispatching_while_another_handle_starts_workers(monkeypatch):
    Loader = _make_cls()
    _ray_mode(monkeypatch)
    seen = []

    def fake_create_workers(worker_cls, *args, **kwargs):
        # Another handle's __next__ resolved now must be the dispatching driver wrapper.
        seen.append((worker_cls, getattr(Loader, '__next__', None)))
        return []

    monkeypatch.setattr(RayHelper, 'create_workers', staticmethod(fake_create_workers))
    Loader(remote_group='g', instance_id='a')
    Loader(remote_group='g', instance_id='b')
    driver_next = _remote_iterator(Loader)[3]
    assert [w for w, _ in seen] == [Loader, Loader]
    assert all(hasattr(n, '_execute') for _, n in seen)
    assert Loader.__next__ is driver_next


def test_driver_pair_carries_the_ray_contract_and_runs_the_body_on_a_replica(monkeypatch):
    Loader = _make_cls()
    _ray_mode(monkeypatch)
    driver_iter, driver_next = _remote_iterator(Loader)[2:]
    assert inspect.unwrap(driver_next).__ray_num_returns__ == 2
    assert '_dispatch_context' in inspect.signature(inspect.unwrap(driver_next)).parameters
    # A replica has no _actors, so the wrapper falls through to the actor body.
    monkeypatch.setenv('WORKER_NAME', 'w-0')
    replica = Loader.__new__(Loader)
    assert driver_iter(replica) is None
    assert [driver_next(replica) for _ in range(3)] == [(1, False), (2, False), ([], True)]

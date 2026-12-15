# Copyright (c) ModelScope Contributors. All rights reserved.
"""Building replicas of an iterable component must not touch the class the driver handles share."""
import sys

from twinkle import remote_class, remote_function
from twinkle.infra._ray import RayHelper
from twinkle.infra.dispatch import _actor_class, _remote_iterator


def _make_cls():

    @remote_class()
    class Loader:

        @remote_function(dispatch='slice', collect='none')
        def __iter__(self):
            return iter([])

    return Loader


def test_actor_class_carries_the_actor_pair_without_touching_cls():
    Loader = _make_cls()
    declared = Loader.__dict__['__iter__']
    actor_cls = _actor_class(Loader)
    assert _actor_class(Loader) is actor_cls
    actor_iter, actor_next = _remote_iterator(Loader)[:2]
    assert actor_cls.__dict__['__iter__'] is actor_iter and actor_cls.__dict__['__next__'] is actor_next
    assert issubclass(actor_cls, Loader)
    assert (actor_cls.__name__, actor_cls.__qualname__, actor_cls.__module__) == (Loader.__name__, Loader.__qualname__,
                                                                                   Loader.__module__)
    assert Loader.__dict__['__iter__'] is declared and '__next__' not in Loader.__dict__


def test_live_handle_keeps_dispatching_while_another_handle_starts_workers(monkeypatch):
    Loader = _make_cls()
    infra = sys.modules['twinkle.infra']
    monkeypatch.setattr(infra, '_mode', 'ray')
    monkeypatch.delenv('WORKER_NAME', raising=False)
    monkeypatch.delenv('CLUSTER_NAME', raising=False)
    seen = []

    def fake_create_workers(worker_cls, *args, **kwargs):
        # Another handle's __next__ resolved now must still be the dispatching driver wrapper.
        seen.append((worker_cls, getattr(Loader, '__next__', None)))
        return []

    monkeypatch.setattr(RayHelper, 'create_workers', staticmethod(fake_create_workers))
    Loader(remote_group='g', instance_id='a')
    Loader(remote_group='g', instance_id='b')
    driver_next = _remote_iterator(Loader)[3]
    assert [w for w, _ in seen] == [_actor_class(Loader)] * 2
    assert hasattr(seen[1][1], '_execute') and seen[1][1] is driver_next
    assert Loader.__next__ is driver_next

# Copyright (c) ModelScope Contributors. All rights reserved.
"""ClusterAdapter must survive ray argument serialization: the process-local _lock is dropped
in __getstate__ and rebuilt fresh in __setstate__ (a lock cannot cross a process boundary)."""
import pickle
import threading

from twinkle_agentic.async_rl.cluster_adapter import ClusterAdapter


class _Role:
    """Picklable stand-in for a ray sampler handle."""

    def __init__(self):
        self.added = []
        self.removed = []

    def pressure(self):
        return 0.5

    def add_workers(self, count, warmup=None, ranks=None):
        self.added.append((count, tuple(ranks or ())))
        if warmup is not None:
            warmup(self)
        return list(ranks or ())

    def remove_workers(self, k=0, ranks=None):
        # Mirrors worker_mixin.remove_workers(k=0, ranks=None) -> released ranks: reclaim calls it
        # with ranks only (k defaults 0), _move calls it with a positional count only.
        released = list(ranks) if ranks is not None else list(range(k))
        self.removed.append((k, tuple(released)))
        return released


class _Model:
    """Picklable stand-in for the ray trainer model handle."""

    def __init__(self):
        self.offloads = 0
        self.reloads = 0

    def offload_to_cpu(self):
        self.offloads += 1

    def reload_to_gpu(self):
        self.reloads += 1


class _Warm:
    """Picklable object whose bound method stands in for the ray manager's warm."""

    def __init__(self):
        self.calls = []

    def warm(self, sub):
        self.calls.append(sub)


def _adapter():
    return ClusterAdapter(
        {'sampler': _Role()},
        model=_Model(),
        lend_ranks=[0, 1],
        spare_ranks=[2, 3],
        warmups={'sampler': _Warm().warm},
        widths={'sampler': 2},
        window=4,
        cooldown=8)


def test_cluster_adapter_survives_ray_serialization():
    adapter = _adapter()
    # Round trip must succeed despite the process-local threading.Lock.
    clone = pickle.loads(pickle.dumps(adapter))
    assert isinstance(clone._lock, type(threading.Lock()))
    assert clone._lock.acquire(blocking=False)
    clone._lock.release()
    assert clone.lend_ranks == (0, 1)
    assert clone.widths == {'sampler': 2}
    assert clone.window == 4
    assert set(clone.warmups) == {'sampler'}

    # adjust runs under the rebuilt lock
    clone.adjust()
    assert len(clone._history['sampler']) == 1

    # lend/reclaim exercise the rebuilt lock and the survived warmup bound method
    clone.lend(train_idle_ratio=1.0)
    assert clone._lent == 'sampler'
    assert clone.model.offloads == 1
    assert clone.roles['sampler'].added
    clone.reclaim()
    assert clone._lent is None
    assert clone.model.reloads >= 1
    assert clone.roles['sampler'].removed == [(0, (0, 1))]
    assert len(clone._switch_overheads) == 1

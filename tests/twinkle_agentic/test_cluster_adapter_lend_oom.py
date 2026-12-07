# Copyright (c) ModelScope Contributors. All rights reserved.
"""Lend must graceful-skip on CUDA OOM (typed, ray-wrapped cause, or string-only); non-OOM errors still raise."""
import pytest
import torch

from twinkle_agentic.async_rl.cluster_adapter import ClusterAdapter


class _Role:
    def __init__(self, add_exc=None, remove_exc=None):
        self.added = []
        self.removed = []
        self._add_exc = add_exc
        self._remove_exc = remove_exc

    def pressure(self):
        return 0.5

    def add_workers(self, count, warmup=None, ranks=None):
        if self._add_exc is not None:
            raise self._add_exc
        self.added.append((count, tuple(ranks or ())))
        if warmup is not None:
            warmup(self)
        return list(ranks or ())

    def remove_workers(self, k=0, ranks=None):
        if self._remove_exc is not None:
            raise self._remove_exc
        released = list(ranks) if ranks is not None else list(range(k))
        self.removed.append((k, tuple(released)))
        return released


class _Model:
    def __init__(self):
        self.offloads = 0
        self.reloads = 0

    def offload_to_cpu(self):
        self.offloads += 1

    def reload_to_gpu(self):
        self.reloads += 1


def _adapter(role):
    return ClusterAdapter(
        {'sampler': role},
        model=_Model(),
        lend_ranks=[0, 1],
        spare_ranks=[2, 3],
        warmups={'sampler': lambda sub: None},
        widths={'sampler': 2},
        window=4,
        cooldown=8)


def _oom():
    return torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 3.00 GiB.')


def test_lend_oom_typed_skips_without_crash():
    role = _Role(add_exc=_oom())
    adapter = _adapter(role)
    adapter.lend(train_idle_ratio=1.0)
    assert adapter._lent is None
    assert role.removed == [(0, (0, 1))]  # half-built replica retired on the attempted ranks
    assert adapter.model.reloads == 1
    assert adapter.model.offloads == 1


def test_lend_oom_ray_wrapped_cause_skips():
    wrapped = RuntimeError('ray::SamplingDriver.add_workers() failed')
    wrapped.__cause__ = _oom()
    role = _Role(add_exc=wrapped)
    adapter = _adapter(role)
    adapter.lend(train_idle_ratio=1.0)
    assert adapter._lent is None
    assert adapter.model.reloads == 1
    assert role.removed == [(0, (0, 1))]


def test_lend_oom_string_only_skips():
    role = _Role(add_exc=RuntimeError('CUDA out of memory. Tried to allocate 3.00 GiB.'))
    adapter = _adapter(role)
    adapter.lend(train_idle_ratio=1.0)
    assert adapter._lent is None
    assert adapter.model.reloads == 1


def test_lend_non_oom_still_raises():
    role = _Role(add_exc=ValueError('bad ranks'))
    adapter = _adapter(role)
    with pytest.raises(ValueError, match='bad ranks'):
        adapter.lend(train_idle_ratio=1.0)
    assert adapter._lent is None
    assert adapter.model.reloads == 1  # non-OOM: reload then raise
    assert role.removed == []  # no OOM cleanup for a non-OOM error


def test_lend_headroom_ok_grows():
    role = _Role()
    adapter = _adapter(role)
    adapter.lend(train_idle_ratio=1.0)
    assert adapter._lent == 'sampler'
    assert role.added == [(1, (0, 1))]
    assert adapter.model.reloads == 0
    assert role.removed == []


def test_lend_oom_cleanup_failure_still_recovers():
    role = _Role(add_exc=_oom(), remove_exc=RuntimeError('actor already dead'))
    adapter = _adapter(role)
    adapter.lend(train_idle_ratio=1.0)  # cleanup raises but must not crash the trainer
    assert adapter._lent is None
    assert adapter.model.reloads == 1
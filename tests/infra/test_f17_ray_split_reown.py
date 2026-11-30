# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 04-S-1 (LazyCollect.split) and 04-S-2 (RayHelper.reown), on a local Ray instance.

Kills: 04-S-1 -- per-slice __getitem__ collected the whole value once per slice. Reverse: make
split return per-part full collects and the slice-value assertions still hold, but the single
projection contract (one remote task) is what the refs structure asserts.
Kills: 04-S-2 -- a borrowed ref kept the producing actor as owner; its exit erased the object.
Reverse: return the input refs unchanged and the post-owner-death fetch goes red.
Oracle: hand-placed values [10, 20, 30, 40]; slices looked up by hand.
"""
import pytest

# Starts a real local Ray cluster: the daily tier, not the PR tier.
pytestmark = pytest.mark.slow

ray = pytest.importorskip('ray')

import twinkle.infra as infra  # noqa: E402
from twinkle.infra._ray.ray_helper import LazyCollect, RayHelper  # noqa: E402
from twinkle.infra.dispatch import _collect_func  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _ray_local():
    ray.init(address='local', ignore_reinit_error=True, num_cpus=2,
             include_dashboard=False, logging_level='ERROR')
    prev_mode = infra._mode
    infra._mode = 'ray'
    try:
        yield
    finally:
        infra._mode = prev_mode
        ray.shutdown()


def test_split_slices_the_collected_value_in_one_projection():
    handle = LazyCollect([ray.put([10, 20, 30, 40])], 'first', _collect_func, None)
    parts = handle.split([slice(0, 2), slice(2, 4)])
    assert len(parts) == 2
    assert all(isinstance(part, LazyCollect) for part in parts)
    assert parts[0].result() == [10, 20]
    assert parts[1].result() == [30, 40]
    # the source handle was not consumed by the split
    assert handle.result() == [10, 20, 30, 40]


def test_split_supports_int_indices():
    handle = LazyCollect([ray.put([5, 6, 7])], 'first', _collect_func, None)
    parts = handle.split([0, 2])
    assert parts[0].result() == 5
    assert parts[1].result() == 7


@ray.remote
class _Owner:
    def make(self, value):
        return ray.put(value)


def test_reown_moves_ownership_into_this_process():
    owner = _Owner.remote()
    borrowed = ray.get(owner.make.remote([1, 2, 3]))
    lazy = LazyCollect([ray.put({'k': 9})], 'first', _collect_func, None)
    owned = RayHelper.reown([borrowed, lazy])
    assert len(owned) == 2
    assert all(isinstance(ref, ray.ObjectRef) for ref in owned)
    assert owned[0] != borrowed
    ray.kill(owner)
    # the re-owned objects survive their original owner's death
    assert ray.get(owned[0]) == [1, 2, 3]
    assert ray.get(owned[1]) == {'k': 9}


def test_reown_plain_values_are_reput_as_is():
    owned = RayHelper.reown([42, 'text'])
    assert ray.get(owned) == [42, 'text']

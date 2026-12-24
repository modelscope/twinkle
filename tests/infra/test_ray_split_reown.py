# Copyright (c) ModelScope Contributors. All rights reserved.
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
def _read_view(view):
    return view.result()


def test_field_view_and_chained_split():
    handle = LazyCollect([ray.put({'logps': [1, 2, 3, 4]})], 'first', _collect_func, None)
    logps = handle.field('logps')
    assert logps.result() == [1, 2, 3, 4]
    assert len(logps) == 4
    assert logps[1].result() == 2

    parts = handle.field('logps').split([slice(0, 2), slice(2, 4)])
    nested = parts[0].split([0, 1])
    assert [part.result() for part in nested] == [1, 2]
    assert parts[1].result() == [3, 4]
    assert parts[1][0].result() == 3
    assert ray.get(_read_view.remote(handle.field('logps'))) == [1, 2, 3, 4]
    assert ray.get(_read_view.remote(parts[0])) == [1, 2]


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

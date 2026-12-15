# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

# Starts a real local Ray cluster: the daily tier, not the PR tier.
pytestmark = pytest.mark.slow

ray = pytest.importorskip('ray')

import twinkle.infra as infra  # noqa: E402
from twinkle import DeviceMesh  # noqa: E402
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
    handle = LazyCollect([ray.put(list(range(6)))], 'first', _collect_func, None)
    parts = handle.split([slice(0, 4), slice(4, 6)])
    assert len(parts) == 2
    assert all(isinstance(part, LazyCollect) for part in parts)
    assert parts[0].result() == [0, 1, 2, 3]
    assert parts[1].result() == [4, 5]
    # the source handle was not consumed by the split
    assert handle.result() == list(range(6))


def test_uncollected_without_mesh_keeps_one_lazy_handle_per_worker_result():
    handle = LazyCollect([ray.put([10, 20]), ray.put([30, 40])], 'none', _collect_func, None)

    shards = handle.uncollected()

    assert len(shards) == 2
    assert all(isinstance(shard, LazyCollect) for shard in shards)
    assert [shard.result() for shard in shards] == [[10, 20], [30, 40]]


@pytest.mark.parametrize(('mesh', 'expected'), [
    (DeviceMesh.from_sizes(world_size=4, dp_size=2, tp_size=2), [['r0'], ['r2']]),
    (DeviceMesh.from_sizes(world_size=4, dp_size=2, pp_size=2), [['r2'], ['r3']]),
])
def test_uncollected_selects_data_rank_representatives(mesh, expected):
    handle = LazyCollect([ray.put([f'r{rank}']) for rank in range(4)], 'none', _collect_func, mesh)

    shards = handle.uncollected()

    assert len(shards) == mesh.data_world_size
    assert [shard.result() for shard in shards] == expected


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

# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

pytestmark = pytest.mark.slow

ray = pytest.importorskip('ray')

import twinkle.infra as infra  # noqa: E402
from twinkle.infra._ray.ray_helper import (LazyCollect, check_slice_plan, plan_slices,  # noqa: E402
                                           slice_dp_stride)
from twinkle.infra.dispatch import _collect_func, _dispatch_args  # noqa: E402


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


@ray.remote
class _CollectCounter:
    def __init__(self):
        self.count = 0

    def bump(self):
        self.count += 1

    def value(self):
        return self.count


@pytest.fixture
def counter():
    handle = _CollectCounter.remote()

    def counting(method, result, device_mesh=None):
        ray.get(handle.bump.remote())
        return _collect_func(method, result, device_mesh=device_mesh)

    yield counting, handle


def _collects(handle):
    return ray.get(handle.value.remote())


def _handle(value, collect_func):
    return LazyCollect([ray.put(value)], 'first', collect_func, None)


def test_slice_collects_the_payload_exactly_once(counter):
    counting, handle = counter
    lazy = _handle([10, 20, 30, 40], counting)
    kind, structure, parts = lazy._slice(2, False, 'slice')
    assert (kind, structure) == ('sequence', 4)
    assert len(parts) == 2
    assert _collects(handle) == 1


def test_slice_still_collects_once_for_a_value_it_cannot_slice(counter):
    counting, handle = counter
    lazy = _handle(42, counting)
    kind, structure, parts = lazy._slice(2, False, 'slice')
    assert (kind, structure, parts) == ('scalar', None, None)
    assert _collects(handle) == 1


def test_dispatch_args_collects_a_handle_once_for_every_worker(counter):
    counting, handle = counter
    lazy = _handle([10, 20, 30, 40], counting)
    parts = _dispatch_args(['w0', 'w1'], 'slice', 'all', None, (lazy,), {})
    assert [args[0].result() for _, args, _ in parts] == [[10, 20], [30, 40]]
    assert _collects(handle) == 1


def test_one_collect_serves_a_collect_and_a_later_split_of_the_same_handle(counter):
    counting, handle = counter
    lazy = _handle([10, 20, 30, 40], counting)
    assert lazy._slice(2, False, 'slice')[0] == 'sequence'
    assert _collects(handle) == 1


def test_slice_hands_each_worker_the_rows_plan_slices_assigned(counter):
    counting, _ = counter
    value = [10, 20, 30, 40, 50]
    lazy = _handle(value, counting)
    _, _, parts = lazy._slice(2, False, 'slice')
    assert [ray.get(part) for part in parts] == [value[part] for part in plan_slices(5, 2, False, None)]


def test_slice_source_handle_is_left_unconsumed(counter):
    counting, _ = counter
    lazy = _handle([10, 20, 30, 40], counting)
    lazy._slice(2, False, 'slice')
    assert lazy.result() == [10, 20, 30, 40]


def test_slice_puts_every_part_as_its_own_object(counter):
    counting, _ = counter
    lazy = _handle([10, 20, 30, 40], counting)
    _, _, parts = lazy._slice(4, False, 'slice')
    assert len(set(parts)) == 4
    assert all(isinstance(part, ray.ObjectRef) for part in parts)


def test_plan_slices_spreads_a_remainder_over_the_first_workers():
    assert plan_slices(5, 2, False, None) == [slice(0, 3), slice(3, 5)]


def test_plan_slices_covers_every_element_exactly_once():
    for size in range(1, 9):
        for length in range(1, 5):
            covered = [index for part in plan_slices(size, length, False, None) for index in range(*part.indices(size))]
            assert covered == list(range(size))


def test_check_slice_plan_refuses_a_plan_that_starves_a_worker():
    with pytest.raises(ValueError, match=r'worker\(s\) \[2\]'):
        check_slice_plan(plan_slices(2, 3, False, None), 'slice', 3, 'element')


def test_check_slice_plan_returns_a_sound_plan_untouched():
    parts = plan_slices(4, 2, False, None)
    assert check_slice_plan(parts, 'slice', 2, 'element') is parts


def test_slice_dp_stride_refuses_a_length_that_cannot_tile_the_mesh():
    with pytest.raises(ValueError, match='cannot tile mesh world_size=4'):
        slice_dp_stride(3, _Mesh(4))


def test_slice_dp_stride_refuses_a_missing_mesh():
    with pytest.raises(ValueError, match='slice_dp dispatch requires a device_mesh'):
        slice_dp_stride(2, None)


class _Mesh:

    def __init__(self, world_size):
        self.world_size = world_size

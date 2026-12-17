# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

pytestmark = pytest.mark.slow

ray = pytest.importorskip('ray')


@pytest.fixture(scope='module', autouse=True)
def _ray_local():
    ray.init(address='local', ignore_reinit_error=True, num_cpus=2,
             include_dashboard=False, logging_level='ERROR')
    try:
        yield
    finally:
        ray.shutdown()


@ray.remote(num_cpus=0)
def _cpu_only():
    import sys
    import twinkle.infra._ray.ray_helper as ray_helper

    ray_helper._release_gpu_memory()
    torch = sys.modules.get('torch')
    return torch is None or not torch.cuda.is_initialized()


def test_release_is_a_no_op_where_cuda_was_never_initialised():
    assert ray.get(_cpu_only.remote()) is True

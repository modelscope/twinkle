# Copyright (c) ModelScope Contributors. All rights reserved.
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import pytest

pytest.importorskip('ray')

from twinkle.infra._ray.ray_helper import RayHelper


def test_create_workers_waits_concurrently(monkeypatch):
    import ray

    barrier = Barrier(2, timeout=5)
    workers = [Mock(), Mock()]
    monkeypatch.setattr(RayHelper, '_create_workers', lambda worker: [worker])
    monkeypatch.setattr(ray, 'get', lambda refs, timeout: barrier.wait())
    monkeypatch.setattr(RayHelper, 'release_workers', Mock())
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(RayHelper.create_workers, workers)) == [[worker] for worker in workers]


@pytest.mark.parametrize('device_type,omp_threads,expected_threads', [
    ('CPU', None, None),
    ('CUDA', None, '1'),
    ('CUDA', '14', '14'),
])
def test_worker_environment_and_thread_default(monkeypatch, device_type, omp_threads, expected_threads):
    import ray

    monkeypatch.setenv('RAY_RAYLET_PID', '12345')
    monkeypatch.setenv('TWINKLE_RAY_REGISTRY_NAME', 'test-registry')
    if omp_threads is None:
        monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    else:
        monkeypatch.setenv('OMP_NUM_THREADS', omp_threads)
    # Placements carry node_ip; drive the env-var seam with a Mock worker, supplying the
    # address directly and resolving refs by identity.
    placements = [{'placement_group': None, 'node_ip': '127.0.0.1', 'gpu_rank': [0]}]
    monkeypatch.setattr(ray, 'get', lambda value, **kwargs: value)
    monkeypatch.setattr(RayHelper, 'group_info', lambda group: {'device_type': device_type, 'placements': placements})
    monkeypatch.setattr(RayHelper, 'get_master_id_port', lambda group: ('127.0.0.1', 1234))
    monkeypatch.setattr(RayHelper, '_created_actors', [])
    worker = Mock()
    monkeypatch.setattr(RayHelper, '_get_remote_component', lambda worker_cls: worker)

    RayHelper.create_workers(object, 'test', 'all', instance_id='test-instance')

    env = worker.options.call_args.kwargs['runtime_env']['env_vars']
    assert 'RAY_RAYLET_PID' not in env
    assert env['TWINKLE_RAY_REGISTRY_NAME'] == 'test-registry'
    assert env['RANK'] == '0'
    if expected_threads is None:
        assert 'OMP_NUM_THREADS' not in env
    else:
        assert env['OMP_NUM_THREADS'] == expected_threads


def test_ray_mode_refuses_a_torchrun_driver(monkeypatch):
    """torchrun's TORCHELASTIC_USE_AGENT_STORE would hang Ray workers' rendezvous;
    the mismatch is refused before anything is created.
    """
    import twinkle

    monkeypatch.setenv('TORCHELASTIC_USE_AGENT_STORE', 'True')
    with pytest.raises(ValueError, match='cannot be started by torchrun'):
        twinkle.initialize(mode='ray')
    monkeypatch.delenv('TORCHELASTIC_USE_AGENT_STORE')

# Copyright (c) ModelScope Contributors. All rights reserved.
from unittest.mock import Mock

import pytest

pytest.importorskip('ray')

from twinkle.infra._ray.ray_helper import RayHelper


def test_worker_uses_destination_raylet_pid(monkeypatch):
    import ray

    monkeypatch.setenv('RAY_RAYLET_PID', '12345')
    monkeypatch.setenv('TWINKLE_RAY_REGISTRY_NAME', 'test-registry')
    # Placements carry node_ip; drive the env-var seam with a Mock worker, supplying the
    # address directly and resolving refs by identity.
    placements = [{'placement_group': None, 'node_ip': '127.0.0.1'}]
    monkeypatch.setattr(ray, 'get', lambda value, **kwargs: value)
    monkeypatch.setattr(RayHelper, 'group_info', lambda group: {'device_type': 'CPU', 'placements': placements})
    monkeypatch.setattr(RayHelper, 'get_master_id_port', lambda group, bundle_index: ('127.0.0.1', 1234))
    monkeypatch.setattr(RayHelper, '_created_actors', [])
    worker = Mock()
    monkeypatch.setattr(RayHelper, '_get_remote_component', lambda worker_cls: worker)

    RayHelper.create_workers(object, 'test', 'all', instance_id='test-instance')

    env = worker.options.call_args.kwargs['runtime_env']['env_vars']
    assert 'RAY_RAYLET_PID' not in env
    assert env['TWINKLE_RAY_REGISTRY_NAME'] == 'test-registry'
    assert env['RANK'] == '0'


def test_ray_mode_refuses_a_torchrun_driver(monkeypatch):
    """torchrun's TORCHELASTIC_USE_AGENT_STORE would hang Ray workers' rendezvous;
    the mismatch is refused before anything is created.
    """
    import twinkle

    monkeypatch.setenv('TORCHELASTIC_USE_AGENT_STORE', 'True')
    with pytest.raises(ValueError, match='cannot be started by torchrun'):
        twinkle.initialize(mode='ray')
    monkeypatch.delenv('TORCHELASTIC_USE_AGENT_STORE')

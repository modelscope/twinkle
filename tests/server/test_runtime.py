# Copyright (c) ModelScope Contributors. All rights reserved.
"""init_twinkle_runtime forwards ncpu_proc_per_node only when provided (processor), never when unset."""
from __future__ import annotations

from twinkle_server.runtime import init_twinkle_runtime
from unittest import mock


def test_model_sampler_path_does_not_forward_ncpu_proc_per_node():
    with mock.patch('twinkle.initialize') as init, mock.patch('twinkle.DeviceMesh') as mesh:
        mesh.from_sizes.return_value = 'MESH'
        result = init_twinkle_runtime(False, 2, device_group='DG', device_mesh_dict={'sizes': [2]})
    assert result == 'MESH'
    kwargs = init.call_args.kwargs
    assert 'ncpu_proc_per_node' not in kwargs
    assert kwargs['nproc_per_node'] == 2 and kwargs['groups'] == ['DG']
    mesh.from_sizes.assert_called_once_with(sizes=[2])


def test_replica_passes_opt_in_torch_settings_to_its_workers(monkeypatch):
    from twinkle_server.resources.runtime import RayRuntime

    from twinkle.infra import _torch_setup

    key = _torch_setup.EXTRA_TORCH_KWARGS_ENV
    runtime = RayRuntime('acceptance', allocation_timeout=1, shutdown_timeout=1)
    opted_in = runtime.deployment_options({}, 'qwen4', {key: '{"full_determinism": true}'})
    default = runtime.deployment_options({}, 'other-model')
    for options, expected in ((opted_in, True), (default, False)):
        env = options['ray_actor_options']['runtime_env']['env_vars']
        monkeypatch.setenv(key, env[key])
        with mock.patch('twinkle.initialize') as init, mock.patch('twinkle.DeviceMesh'):
            init_twinkle_runtime(False, 2, device_group='DG', device_mesh_dict={})
        assert init.call_args.kwargs['extra_torch_kwargs'] == _torch_setup.normalize({'full_determinism': expected})


def test_processor_path_forwards_ncpu_proc_per_node_and_named_mesh():
    with mock.patch('twinkle.initialize') as init, mock.patch('twinkle.DeviceMesh') as mesh:
        mesh.return_value = 'NAMED_MESH'
        result = init_twinkle_runtime(
            False, 1, device_group='DG', device_mesh_dict={'mesh_dim_names': ['dp']}, ncpu_proc_per_node=8)
    assert result == 'NAMED_MESH'
    assert init.call_args.kwargs['ncpu_proc_per_node'] == 8
    mesh.assert_called_once_with(mesh_dim_names=['dp'])


def test_mock_backend_returns_none_and_uses_single_cpu_proc():
    with mock.patch('twinkle.initialize') as init, mock.patch('twinkle.DeviceMesh'):
        result = init_twinkle_runtime(True, 1, device_group='DG', device_mesh_dict={})
    assert result is None
    assert init.call_args.kwargs['ncpu_proc_per_node'] == 1

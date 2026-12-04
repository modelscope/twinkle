# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression guard for backend-worker env propagation (F9-④ / defect88).

Server-side perf instruments (checkpoint_manager save_training/save_sampler total latency) gate on
``TWINKLE_PERF`` in the Serve replica's ``os.environ`` -- the replica is where checkpoint_manager runs
-- and twinkle's own timing gate reads it in the training workers. The key must therefore reach both
runtime envs: the backend workers' through ``SHARED_WORKER_ENV_KEYS`` -> ``build_propagated_env_vars``
-> the Ray runtime_env ``env_vars`` that seeds every worker, and the Serve applications' through
``build_worker_env_vars()`` in ``ServerLauncher._deployment_options``. Otherwise the instruments stay
silent even when the client sets ``TWINKLE_PERF=1`` (the F9-④ disk-fraction instrument emitted nothing
before this fix).
The worker setup hook (defect88) rides the same path and is guarded here against regression too.
"""
from __future__ import annotations

import os
from unittest.mock import Mock

import pytest

from twinkle_server.config.env_propagation import (
    CHECKPOINT_STORAGE_LIMIT_ENV,
    SHARED_WORKER_ENV_KEYS,
    build_propagated_env_vars,
    build_shared_env_vars,
)


def test_perf_and_hook_keys_are_shared():
    assert 'TWINKLE_PERF' in SHARED_WORKER_ENV_KEYS
    assert 'TWINKLE_WORKER_SETUP_HOOK' in SHARED_WORKER_ENV_KEYS


def test_shared_env_propagates_perf_when_set(monkeypatch):
    monkeypatch.setenv('TWINKLE_PERF', '1')
    monkeypatch.setenv('TWINKLE_WORKER_SETUP_HOOK', 'some.plugin:register')
    shared = build_shared_env_vars()
    assert shared.get('TWINKLE_PERF') == '1'
    assert shared.get('TWINKLE_WORKER_SETUP_HOOK') == 'some.plugin:register'


def test_shared_env_omits_perf_when_unset(monkeypatch):
    monkeypatch.delenv('TWINKLE_PERF', raising=False)
    assert 'TWINKLE_PERF' not in build_shared_env_vars()


def test_propagated_env_includes_perf(monkeypatch):
    monkeypatch.setenv('TWINKLE_PERF', '1')
    assert build_propagated_env_vars().get('TWINKLE_PERF') == '1'


def test_ray_runtime_env_seeds_workers_with_perf(monkeypatch):
    from twinkle_server.launcher.server_launcher import build_ray_runtime_env

    monkeypatch.setenv('TWINKLE_PERF', '1')
    runtime_env = build_ray_runtime_env()
    assert runtime_env.get('env_vars', {}).get('TWINKLE_PERF') == '1'


def test_checkpoint_storage_limit_is_set_for_serve_workers_and_cleared_when_unconfigured(monkeypatch, tmp_path):
    from twinkle_server.config import ServerConfig
    from twinkle_server.launcher.server_launcher import ServerLauncher

    for key in (CHECKPOINT_STORAGE_LIMIT_ENV, 'TWINKLE_PERSISTENCE_MODE', 'TWINKLE_TELEMETRY_ENABLED'):
        monkeypatch.setenv(key, '')
    path = tmp_path / 'server.yaml'
    path.write_text('checkpoint_storage_limit_gb: 300\n')
    launcher = ServerLauncher(ServerConfig.from_yaml(path))
    launcher._configure_environment()
    assert build_propagated_env_vars()[CHECKPOINT_STORAGE_LIMIT_ENV] == '300000000000'
    launcher = ServerLauncher(ServerConfig())
    launcher._configure_environment()
    assert CHECKPOINT_STORAGE_LIMIT_ENV not in build_propagated_env_vars()


def test_serve_application_env_carries_perf(monkeypatch, tmp_path):
    """checkpoint_manager reads ``TWINKLE_PERF`` inside the Serve replica: the Serve application's own
    runtime env must carry the key, which is what ``_deployment_options`` is responsible for."""
    from twinkle_server.config import ServerConfig
    from twinkle_server.launcher.server_launcher import ServerLauncher

    monkeypatch.setenv('TWINKLE_PERF', '1')
    path = tmp_path / 'server.yaml'
    path.write_text('{}\n')
    launcher = ServerLauncher(ServerConfig.from_yaml(path))
    env_vars = launcher._deployment_options({})['ray_actor_options']['runtime_env']['env_vars']
    assert env_vars.get('TWINKLE_PERF') == '1'


def test_managed_replica_bootstrap_does_not_rewrite_process_environment(monkeypatch):
    from twinkle import infra
    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle_server.resources.runtime import RayRuntime

    monkeypatch.delenv('TWINKLE_SESSION_ID', raising=False)
    runtime = RayRuntime('acceptance', allocation_timeout=1, shutdown_timeout=1)
    env = runtime.deployment_options({}, 'training-a')['ray_actor_options']['runtime_env']['env_vars']
    assert env['TWINKLE_SESSION_ID'] == 'training-a'
    assert env['TWINKLE_RAY_NAMESPACE'] == 'acceptance'
    assert env['TWINKLE_RAY_REGISTRY_NAME'] == 'training-a-registry'
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    for attr in ('_mode', '_device_group', '_extra_torch_kwargs', '_lazy_collect', '_name', '_notifier'):
        monkeypatch.setattr(infra, attr, getattr(infra, attr))
    monkeypatch.setattr(RayHelper, 'initialize', Mock())
    monkeypatch.setattr(infra._torch_setup, 'apply', infra._torch_setup.normalize)
    putenv = Mock()
    monkeypatch.setattr(os, 'putenv', putenv)

    infra.initialize(mode='ray', groups=[])

    putenv.assert_not_called()


@pytest.mark.parametrize(('yaml_value', 'inherited', 'expected'), [
    ('true', '0', '1'),
    ('false', '1', '0'),
    (None, '0', '0'),
    (None, None, None),
])
def test_launch_config_sets_driver_and_worker_trust_remote_code(monkeypatch, tmp_path, yaml_value, inherited, expected):
    from twinkle_server.config import ServerConfig
    from twinkle_server.launcher.server_launcher import ServerLauncher, build_ray_runtime_env

    key = 'TWINKLE_TRUST_REMOTE_CODE'
    monkeypatch.setenv(key, inherited or '')
    if inherited is None:
        monkeypatch.delenv(key)
    for name in ('TWINKLE_PERSISTENCE_MODE', 'TWINKLE_TELEMETRY_ENABLED', 'TWINKLE_MODEL_ID_ALIASES'):
        monkeypatch.setenv(name, '')
    path = tmp_path / 'server.yaml'
    path.write_text(f'trust_remote_code: {yaml_value}\n' if yaml_value else '{}\n')
    launcher = ServerLauncher(ServerConfig.from_yaml(path))
    launcher._configure_environment()
    assert os.environ.get(key) == expected
    assert build_ray_runtime_env().get('env_vars', {}).get(key) == expected
    assert launcher._deployment_options({})['ray_actor_options']['runtime_env']['env_vars'].get(key) == expected

    override = {'ray_actor_options': {'runtime_env': {'env_vars': {key: 'deployment-override'}}}}
    assert launcher._deployment_options(override)['ray_actor_options']['runtime_env']['env_vars'][key] == (
        'deployment-override')

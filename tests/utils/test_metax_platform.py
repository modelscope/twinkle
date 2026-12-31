# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

import twinkle.utils.platforms.base as platforms_base
from twinkle import DeviceGroup
from twinkle.infra._ray.resource_manager import ResourceManager
from twinkle.utils.platforms import metax
from twinkle.utils.platforms.base import Platform


@pytest.fixture
def fresh_platform_probe():
    # get_platform is lru_cached (perf #493); clear it so the mocked PATH probe re-runs
    # and the simulated platform does not leak into other tests.
    Platform.get_platform.cache_clear()
    yield
    Platform.get_platform.cache_clear()


def _stub_publish_addresses(self):
    for placements in self.device_groups.values():
        for placement in placements:
            placement['node_ip'] = '127.0.0.1'
    for placement in self.rank_placements.values():
        placement['node_ip'] = '127.0.0.1'


def _only_mx_smi(name):
    return '/usr/bin/mx-smi' if name == 'mx-smi' else None


def test_is_metax_available(monkeypatch):
    monkeypatch.setattr(metax.shutil, 'which', _only_mx_smi)
    assert metax.is_metax_available() is True
    monkeypatch.setattr(metax.shutil, 'which', lambda name: None)
    assert metax.is_metax_available() is False


def test_get_platform_autodetects_metax(monkeypatch, fresh_platform_probe):
    monkeypatch.setattr(platforms_base.shutil, 'which', _only_mx_smi)
    assert Platform.get_platform() is metax.Metax


def test_get_platform_explicit_names():
    assert Platform.get_platform('MXC') is metax.Metax
    assert Platform.get_platform('METAX') is metax.Metax
    assert Platform.get_platform('mxc') is metax.Metax


def test_metax_inherits_gpu_behavior():
    from twinkle.utils.platforms.gpu import GPU

    assert issubclass(metax.Metax, GPU)
    assert metax.Metax.visible_device_env() == 'CUDA_VISIBLE_DEVICES'
    assert metax.Metax.device_prefix() == 'cuda'
    assert metax.Metax.device_backend() == 'nccl'


def test_metax_reports_gpu_ray_resource():
    assert metax.Metax.ray_device_type() == 'GPU'


def test_ensure_vllm_metax_patch_noop_without_package(monkeypatch):
    # vllm_metax is not installed on generic hosts: the call must not raise.
    monkeypatch.setattr(metax, '_vllm_metax_patch_applied', False)
    metax.ensure_vllm_metax_patch()
    assert 'vllm_metax.patch' not in sys.modules


def test_apply_vllm_patch_dispatches_to_platform(monkeypatch, fresh_platform_probe):
    """The generic entry dispatches to the detected platform's hook (metax),
    and stays a no-op on platforms without one (gpu)."""
    calls = []

    def fake_hook():
        calls.append('metax')

    monkeypatch.setattr(metax.Metax, 'ensure_vllm_patch', staticmethod(fake_hook))
    monkeypatch.setattr(platforms_base.shutil, 'which', _only_mx_smi)
    Platform.apply_vllm_patch()
    assert calls == ['metax']

    from twinkle.utils.platforms.gpu import GPU

    monkeypatch.setattr(platforms_base.shutil, 'which', lambda name: None)
    Platform.get_platform.cache_clear()
    Platform.apply_vllm_patch()
    assert calls == ['metax']  # GPU hook is the base no-op
    assert GPU.ensure_vllm_patch is Platform.ensure_vllm_patch


def test_ensure_vllm_metax_patch_prefers_register_out_of_tree(monkeypatch):
    monkeypatch.setattr(metax, '_vllm_metax_patch_applied', False)
    calls = []
    fake_pkg = ModuleType('vllm_metax')
    fake_pkg.__spec__ = ModuleSpec('vllm_metax', None)
    fake_pkg.register_out_of_tree = lambda: calls.append('register')
    monkeypatch.setitem(sys.modules, 'vllm_metax', fake_pkg)
    monkeypatch.setattr(importlib, 'import_module', lambda name: fake_pkg)

    metax.ensure_vllm_metax_patch()
    metax.ensure_vllm_metax_patch()
    assert calls == ['register']
    assert 'vllm_metax.patch' not in sys.modules


def test_ensure_vllm_metax_patch_applies_once(monkeypatch):
    monkeypatch.setattr(metax, '_vllm_metax_patch_applied', False)
    fake_pkg = ModuleType('vllm_metax')
    fake_pkg.__spec__ = ModuleSpec('vllm_metax', None)
    monkeypatch.setitem(sys.modules, 'vllm_metax', fake_pkg)

    calls = []

    def fake_import_module(name):
        if name == 'vllm_metax':
            return fake_pkg
        assert name == 'vllm_metax.patch'
        calls.append(name)
        module = ModuleType(name)
        sys.modules[name] = module
        return module

    monkeypatch.setattr(importlib, 'import_module', fake_import_module)

    metax.ensure_vllm_metax_patch()
    metax.ensure_vllm_metax_patch()
    assert len(calls) == 1
    assert 'vllm_metax.patch' in sys.modules


def test_metax_workers_get_disjoint_maca_visibility(monkeypatch):
    """Two Metax workers must get disjoint, mirrored MACA/CUDA visible devices."""
    from unittest.mock import Mock

    import ray.util.scheduling_strategies

    from twinkle.infra._ray.ray_helper import RayHelper

    pg = object()
    devices = ['0', '1', '2', '3']
    table = {rank: {
        'gpu_rank': device, 'placement_group': pg, 'node_ip': '127.0.0.1'
    } for rank, device in enumerate(devices)}
    monkeypatch.setattr(ray, 'get', lambda value, **kwargs: value)
    monkeypatch.setattr(RayHelper, 'resource_manager', SimpleNamespace(rank_placements=table))
    info = {'device_type': 'MXC'}
    monkeypatch.setattr(RayHelper, 'group_info', lambda group: info)
    monkeypatch.setattr(RayHelper, 'get_master_id_port', lambda placement_group: ('127.0.0.1', 12345))
    monkeypatch.setattr(RayHelper, '_created_actors', [])
    monkeypatch.setattr(Platform, 'get_platform', lambda platform: metax.Metax)
    monkeypatch.setattr(ray.util.scheduling_strategies, 'PlacementGroupSchedulingStrategy',
                        lambda **kwargs: SimpleNamespace(**kwargs))
    remote = Mock()
    remote.options.return_value = remote
    monkeypatch.setattr(RayHelper, '_get_remote_component', lambda worker_cls: remote)

    class Worker:
        pass

    placements = RayHelper.rank_placements([0, 1, 2, 3], width=2)
    info['placements'] = placements
    RayHelper.create_workers(Worker, 'sampler', 'all', instance_id='metax-visibility', placements=placements)

    environments = [call.kwargs['runtime_env']['env_vars'] for call in remote.options.call_args_list]
    pinned = [env['CUDA_VISIBLE_DEVICES'] for env in environments]
    assert pinned == ['0,1', '2,3']
    assert [env['MACA_VISIBLE_DEVICES'] for env in environments] == pinned
    assert not set(pinned[0].split(',')) & set(pinned[1].split(','))


def test_metax_trainer_and_sampler_allocate_against_gpu_resource(monkeypatch):
    """Metax groups must request Ray's GPU resource key for trainer and sampler alike."""
    import ray

    class Remote:

        def __init__(self, func):
            self.func = func

        def options(self, **kwargs):
            return self

        def remote(self):
            return '0,1,2,3' if self.func.__name__ == 'get_visible_devices' else 0

    monkeypatch.setattr(ray, 'remote', Remote)
    monkeypatch.setattr(ray, 'get', lambda value: value)
    monkeypatch.setattr(ray, 'get_runtime_context', lambda: SimpleNamespace(gcs_address='test-gcs'))
    monkeypatch.setattr(ray, 'nodes', lambda: [
        {'NodeID': 'test-node', 'Alive': True, 'Resources': {'GPU': 4, 'CPU': 64}},
    ])
    monkeypatch.setattr(ray.util, 'placement_group', lambda bundles: SimpleNamespace(ready=lambda: True))
    monkeypatch.setattr(Platform, 'get_platform', lambda platform=None: metax.Metax)
    monkeypatch.setattr(ResourceManager, '_publish_addresses', _stub_publish_addresses)

    manager = ResourceManager(
        nproc_per_node=None, ncpu_proc_per_node=2,
        groups=[
            DeviceGroup(name='trainer', ranks=2, device_type='MXC'),
            DeviceGroup(name='sampler', ranks=2, device_type='MXC'),
        ],
    )

    assert [placement['gpu_rank'] for placement in manager.get_group('trainer')] == [[0], [1]]
    assert [placement['gpu_rank'] for placement in manager.get_group('sampler')] == [[2], [3]]

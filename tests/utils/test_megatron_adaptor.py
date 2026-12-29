# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
from unittest.mock import Mock

import pytest

from twinkle.utils import megatron_adaptor as runtime


@pytest.fixture
def npu(monkeypatch):
    monkeypatch.setattr(runtime, '_active', None)
    monkeypatch.setattr(runtime, '_failed', False)
    monkeypatch.setattr(runtime.Platform, 'device_prefix', staticmethod(lambda: 'npu'))
    monkeypatch.delitem(sys.modules, 'megatron.core', raising=False)
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: True if name == 'megatron_adaptor' else None)
    load = Mock()
    monkeypatch.setattr(runtime, '_load_ma', load)
    return load


def test_auto_once_and_no_switch(npu):
    assert runtime.initialize_megatron_adaptor().provider == 'ma'
    runtime.initialize_megatron_adaptor({'provider': 'ma'})
    npu.assert_called_once_with()
    with pytest.raises(RuntimeError, match='Cannot switch'):
        runtime.initialize_megatron_adaptor({'provider': 'none'})


def test_none_inherited_in_platform_hook(npu):
    from twinkle.utils.platforms.npu import NPU
    runtime.initialize_megatron_adaptor({'provider': 'none'})
    NPU.configure_model_config(object())
    runtime.finalize_megatron_npu_patches()
    npu.assert_not_called()


def test_native_gpu(npu, monkeypatch):
    monkeypatch.setattr(runtime.Platform, 'device_prefix', staticmethod(lambda: 'cuda'))
    assert runtime.initialize_megatron_adaptor().provider == 'none'
    with pytest.raises(ValueError, match='requires an NPU'):
        runtime.initialize_megatron_adaptor({'provider': 'ma'})
    npu.assert_not_called()


def test_late_import(npu, monkeypatch):
    monkeypatch.setitem(sys.modules, 'megatron.core', object())
    monkeypatch.delitem(sys.modules, 'megatron_adaptor', raising=False)
    with pytest.raises(RuntimeError, match='before importing'):
        runtime.initialize_megatron_adaptor()
    npu.assert_not_called()


def test_mixed_install(npu, monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: True)
    with pytest.raises(RuntimeError, match='MindSpeed'):
        runtime.initialize_megatron_adaptor({'provider': 'ma'})
    npu.assert_not_called()


@pytest.mark.parametrize('config', [{'provider': 'bad'}, {'typo': 1}, {'provider': 'none', 'gdn_backend': 'torch'}])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        runtime.MegatronAdaptorConfig.parse(config)


@pytest.mark.parametrize('device,fla,triton,expected', [
    ('Ascend950DT_9581', '0.5.2', '3.6.0', True),
    ('Ascend910B', '0.5.2', '3.6.0', False),
    ('Ascend950DT', '0.5.3', '3.6.0', False),
    ('Ascend950DT', '0.5.2', '3.7.0', False),
])
def test_gdn_auto_fallback(monkeypatch, device, fla, triton, expected):
    import torch
    from twinkle.patch import megatron_gdn_npu as gdn

    monkeypatch.setattr(torch, 'npu', Mock(get_device_name=lambda: device), raising=False)
    packages = {'fla-core': fla, 'triton-ascend': triton}
    monkeypatch.setattr(gdn.metadata, 'version', packages.__getitem__)
    assert gdn._needs_torch_gdn() is expected


def test_missing_explicit_provider(npu, monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(ImportError, match='Missing megatron_adaptor'):
        runtime.initialize_megatron_adaptor({'provider': 'ma'})
    npu.assert_not_called()


def test_multilora_rejects_tokens_before_bootstrap(monkeypatch):
    from inspect import unwrap
    from twinkle.model.megatron import multi_lora_megatron as model

    monkeypatch.setattr(runtime, '_active', None)
    monkeypatch.setattr(runtime, '_failed', False)
    monkeypatch.setattr(model, 'requires', lambda _: None)
    monkeypatch.setenv('CUDA_DEVICE_MAX_CONNECTIONS', '1')
    with pytest.raises(ValueError, match='new_special_tokens'):
        unwrap(model.MultiLoraMegatronModel.__init__)(
            object(), 'unused', new_special_tokens=['extra'], megatron_adaptor_config={'provider': 'none'})
    assert runtime._active is None

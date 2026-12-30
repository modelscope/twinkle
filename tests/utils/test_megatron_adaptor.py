# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
from unittest.mock import Mock

import pytest

from twinkle.utils import megatron_adaptor as runtime


@pytest.fixture
def npu(monkeypatch):
    monkeypatch.setattr(runtime, '_active', False)
    monkeypatch.setattr(runtime, '_failed', False)
    monkeypatch.setattr(runtime.Platform, 'device_prefix', staticmethod(lambda: 'npu'))
    monkeypatch.delitem(sys.modules, 'megatron.core', raising=False)
    monkeypatch.delitem(sys.modules, 'mcore_bridge', raising=False)
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: True if name == 'megatron_adaptor' else None)
    load = Mock()
    monkeypatch.setattr(runtime, '_load_ma', load)
    return load


def test_auto_once(npu):
    runtime.initialize_megatron_adaptor()
    runtime.initialize_megatron_adaptor()
    npu.assert_called_once_with()


def test_failed_patch_cannot_retry(npu):
    npu.side_effect = ValueError('partial patch')
    with pytest.raises(ValueError, match='partial patch'):
        runtime.initialize_megatron_adaptor()
    with pytest.raises(RuntimeError, match='Restart'):
        runtime.initialize_megatron_adaptor()
    npu.assert_called_once_with()


def test_native_gpu(npu, monkeypatch):
    monkeypatch.setattr(runtime.Platform, 'device_prefix', staticmethod(lambda: 'cuda'))
    runtime.initialize_megatron_adaptor()
    runtime.finalize_megatron_npu_patches()
    npu.assert_not_called()


@pytest.mark.parametrize('module', ['megatron.core', 'mcore_bridge'])
def test_late_import(npu, monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, object())
    monkeypatch.delitem(sys.modules, 'megatron_adaptor', raising=False)
    with pytest.raises(RuntimeError, match='before importing'):
        runtime.initialize_megatron_adaptor()
    npu.assert_not_called()


def test_mixed_install(npu, monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: True)
    with pytest.raises(RuntimeError, match='MindSpeed'):
        runtime.initialize_megatron_adaptor()
    npu.assert_not_called()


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


def test_missing_adaptor(npu, monkeypatch):
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(ImportError, match='Install MegatronAdaptor'):
        runtime.initialize_megatron_adaptor()
    npu.assert_not_called()


def test_multilora_rejects_tokens_before_bootstrap(monkeypatch):
    from inspect import unwrap
    from twinkle.model.megatron import multi_lora_megatron as model

    monkeypatch.setattr(runtime, '_active', False)
    monkeypatch.setattr(runtime, '_failed', False)
    monkeypatch.setattr(model, 'requires', lambda _: None)
    monkeypatch.setenv('CUDA_DEVICE_MAX_CONNECTIONS', '1')
    with pytest.raises(ValueError, match='new_special_tokens'):
        unwrap(model.MultiLoraMegatronModel.__init__)(
            object(), 'unused', new_special_tokens=['extra'])
    assert not runtime._active


def test_layout_initializes_before_parsing(npu, monkeypatch):
    from types import SimpleNamespace
    from twinkle.model.megatron.strategy import MegatronStrategy

    module = 'megatron.core.transformer.pipeline_parallel_layer_layout'

    def parse(layout):
        npu.assert_called_once_with()
        return layout.count('|') + 1

    parser = SimpleNamespace(get_num_stages_from_str=parse)
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(PipelineParallelLayerLayout=parser))
    monkeypatch.setattr(runtime.importlib.util, 'find_spec', lambda name: name if name != 'mindspeed' else None)
    assert MegatronStrategy.pipeline_layout_num_stages('Et|tL') == 2

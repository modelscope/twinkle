# Copyright (c) ModelScope Contributors. All rights reserved.
"""Megatron LoRA target expansion against mcore-bridge ModelMeta, and adapter-directory reload."""
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model


class _SelfAttention(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.linear_qkv = torch.nn.Linear(4, 4, bias=False)
        self.linear_wk = torch.nn.Linear(4, 4, bias=False)
        self.indexer = torch.nn.Module()
        self.indexer.wk = torch.nn.Linear(4, 4, bias=False)


class _Mlp(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(4, 4, bias=False)
        self.linear_fc1 = torch.nn.Linear(4, 4, bias=False)


class _Layer(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.self_attn = _SelfAttention()
        self.mlp = _Mlp()

    def forward(self, x):
        return self.self_attn.linear_qkv(x) + self.mlp.gate(x)


class _Chunk(torch.nn.Module):

    def __init__(self, meta=None, meta_on_config=False):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([_Layer()])
        self.decoder.loop_gates = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False)])
        if meta is None:
            meta = SimpleNamespace(lora_exclude_modules=('loop_gates', '.indexer', 'linear_wk'), lora_extra_modules=())
        if meta_on_config:
            self.config = SimpleNamespace(model_meta=meta)
        else:
            self.model_meta = meta

    def forward(self, x):
        out = self.decoder.layers[0](x)
        for gate in self.decoder.loop_gates:
            out = out + gate(x)
        return out


class _Wrapper(torch.nn.Module):
    """DDP / Float16Module-style wrapper exposing the inner model as ``module``."""

    def __init__(self, inner):
        super().__init__()
        self.module = inner


class _DummyGroup:

    def __init__(self):
        self.template = SimpleNamespace(processor=None)


class _DummyHost:
    """The minimal MegatronModel surface ``_patch_adapter`` touches, without building Megatron."""

    def __init__(self, model, megatron_model):
        self.model = [model]
        self.optimizer_group = {}
        self.strategy = SimpleNamespace(unwrap_model=lambda m: m)
        self._default_tokenizer = None
        self.active_group = None
        self.get_target_modules = megatron_model.get_target_modules
        self.get_modules_to_save = megatron_model.get_modules_to_save

    def _construct_default_optimizer_group(self):
        return _DummyGroup()


def _megatron_model():
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from twinkle.model.megatron.megatron import MegatronModel
    return MegatronModel


def test_get_target_modules_applies_model_meta_exclusions_and_extras():
    MegatronModel = _megatron_model()
    meta = SimpleNamespace(
        lora_exclude_modules=('loop_gates', '.indexer', 'linear_wk'),
        lora_extra_modules=('mlp.experts.w13', 'mlp.experts.w2'))
    model = _Chunk(meta=meta)

    targets = set(MegatronModel.get_target_modules(model, 'all-linear'))
    assert targets == {
        'decoder.layers.0.self_attn.linear_qkv',
        'decoder.layers.0.mlp.gate',
        'decoder.layers.0.mlp.linear_fc1',
        'mlp.experts.w13',
        'mlp.experts.w2',
    }

    # Explicit names stay verbatim: an exclusion fragment never drops a requested module, and the
    # all-linear-only extras are not appended when no keyword was requested.
    explicit = ['decoder.layers.0.self_attn.linear_wk']
    assert MegatronModel.get_target_modules(model, explicit) == explicit


def test_get_target_modules_reads_model_meta_through_wrapper_and_config():
    MegatronModel = _megatron_model()
    meta = SimpleNamespace(lora_exclude_modules=('loop_gates', ), lora_extra_modules=())
    for chunk in (_Chunk(meta=meta), _Chunk(meta=meta, meta_on_config=True)):
        wrapped = _Wrapper(chunk)
        targets = set(MegatronModel.get_target_modules(wrapped, 'all-linear'))
        assert not any('loop_gates' in name for name in targets)
        assert any(name.endswith('decoder.layers.0.self_attn.linear_qkv') for name in targets)


def test_patch_adapter_from_directory_reexpands_all_linear_with_model_meta(tmp_path, monkeypatch):
    MegatronModel = _megatron_model()
    for name in ('mcore_bridge', 'mcore_bridge.utils'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    bridge = ModuleType('mcore_bridge')
    bridge_utils = ModuleType('mcore_bridge.utils')
    bridge_utils.clear_frozen_quant_init_stash = lambda *args, **kwargs: None
    bridge.utils = bridge_utils
    monkeypatch.setitem(sys.modules, 'mcore_bridge', bridge)
    monkeypatch.setitem(sys.modules, 'mcore_bridge.utils', bridge_utils)

    torch.manual_seed(0)
    base = _Chunk()
    base_state = {key: value.clone() for key, value in base.state_dict().items()}
    expanded = MegatronModel.get_target_modules(base, 'all-linear')
    assert 'decoder.layers.0.self_attn.linear_qkv' in expanded
    trained = get_peft_model(
        base, LoraConfig(r=2, lora_alpha=4, target_modules=expanded, lora_dropout=0.0), adapter_name='default')
    with torch.no_grad():
        for name, param in trained.named_parameters():
            if 'lora_B' in name:
                param.normal_(std=0.1)
    trained.eval()

    adapter_dir = tmp_path / 'adapter'
    trained.save_pretrained(str(adapter_dir))
    # `_adapter_config_for_save` records the caller's request ('all-linear'), not this expansion.
    config_path = adapter_dir / 'adapter_config.json'
    saved = json.loads(config_path.read_text())
    saved['target_modules'] = 'all-linear'
    config_path.write_text(json.dumps(saved))

    fresh = _Chunk()
    fresh.load_state_dict(base_state)
    host = _DummyHost(fresh, MegatronModel)

    MegatronModel._patch_adapter(host, 'default', str(adapter_dir), is_trainable=True)

    wrapped = host.model[0]
    assert isinstance(wrapped, PeftModel)
    assert host.active_group == 'default'
    adapted = {
        name.removeprefix('base_model.model.')
        for name, module in wrapped.named_modules() if hasattr(module, 'lora_A')
    }
    assert adapted == set(expanded)
    assert not any('loop_gates' in name or '.indexer.' in name or 'linear_wk' in name for name in adapted)

    expected_lora = {k: v for k, v in trained.state_dict().items() if '.lora_' in k}
    actual_lora = {k: v for k, v in wrapped.state_dict().items() if '.lora_' in k}
    assert actual_lora.keys() == expected_lora.keys()
    for key, value in expected_lora.items():
        torch.testing.assert_close(actual_lora[key], value)

    wrapped.eval()
    x = torch.randn(3, 4)
    with torch.no_grad():
        torch.testing.assert_close(wrapped(x), trained(x))

# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.megatron.lora_export import hf_export_kwargs, merged_lora_target_modules


def _bridge_export(mg_models,
                   target_device=None,
                   peft_format=False,
                   adapter_name=None,
                   tqdm_desc='',
                   skip_unsupported_export=False,
                   include_module_names=None):
    yield from ()


def _legacy_bridge_export(mg_models,
                          target_device=None,
                          peft_format=False,
                          adapter_name=None,
                          tqdm_desc='',
                          skip_unsupported_export=False):
    yield from ()


def _optimizer_group(targets):
    return {'default': SimpleNamespace(adapter_config=SimpleNamespace(target_modules=targets))}, 'default'


def test_merged_target_modules_map_dotted_names_to_leaf():
    optimizer_group, default_group = _optimizer_group(['model.layers.0.self_attn.q_proj'])
    assert merged_lora_target_modules(optimizer_group, default_group) == ['q_proj']


def test_hf_export_kwargs_skips_unsupported_only_when_allowed():
    optimizer_group, default_group = _optimizer_group(['q_proj'])
    assert hf_export_kwargs(_bridge_export, optimizer_group, default_group, False) == {}
    kwargs = hf_export_kwargs(
        _bridge_export, optimizer_group, default_group, False, allow_skip_unsupported=True)
    assert kwargs == {'skip_unsupported_export': True}


def test_hf_export_kwargs_reports_unsupported_adapter_filter():
    optimizer_group, default_group = _optimizer_group(['q_proj'])
    kwargs = hf_export_kwargs(
        _legacy_bridge_export, optimizer_group, default_group, True, allow_skip_unsupported=True)
    assert kwargs == {'skip_unsupported_export': True}


def test_hf_export_kwargs_filters_and_validates_target_leaf_names():
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(2, 2)
    optimizer_group, default_group = _optimizer_group(['q_proj'])
    kwargs = hf_export_kwargs(
        _bridge_export,
        optimizer_group,
        default_group,
        True,
        model=model,
        allow_skip_unsupported=True)
    assert kwargs == {'skip_unsupported_export': True, 'include_module_names': ['q_proj']}

    optimizer_group, default_group = _optimizer_group(['missing_proj'])
    with pytest.raises(ValueError, match='missing_proj'):
        hf_export_kwargs(_bridge_export, optimizer_group, default_group, True, model=model)


def _build_model_config(monkeypatch, parsed, mixed_precision='bf16', **kwargs):
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from twinkle import Platform
    from twinkle.model.megatron.bridge.mcore import MCoreBridgeBackend

    bridge = SimpleNamespace(hf_to_mcore_config=lambda config: dict(parsed))
    monkeypatch.setitem(sys.modules, 'mcore_bridge', bridge)
    monkeypatch.setitem(
        sys.modules, 'mcore_bridge.model',
        SimpleNamespace(
            get_mcore_model_type=lambda model_type: model_type,
            get_model_meta=lambda model_type: SimpleNamespace(config_cls=lambda **kwargs: kwargs)))
    monkeypatch.setattr(
        Platform,
        'get_platform',
        lambda: SimpleNamespace(configure_model_config=lambda config: None))
    strategy = SimpleNamespace(
        params_type=torch.bfloat16,
        sequence_parallel=False,
        variable_seq_lengths=False,
        mixed_precision=mixed_precision)
    hf_config = SimpleNamespace(architectures=['DeepseekV41ForConditionalGeneration'])
    return MCoreBridgeBackend().build_model_config(hf_config, {}, strategy, **kwargs)


def test_fusion_default_survives_and_explicit_override_flows(monkeypatch):
    parsed = {'hf_model_type': 'deepseek_v41', 'masked_softmax_fusion': False}
    config = _build_model_config(monkeypatch, parsed)
    assert config['masked_softmax_fusion'] is False
    config = _build_model_config(monkeypatch, parsed, masked_softmax_fusion=True)
    assert config['masked_softmax_fusion'] is True


def test_mixed_precision_flags_are_scoped_to_v41(monkeypatch):
    config = _build_model_config(monkeypatch, {'hf_model_type': 'qwen2'})
    assert 'bf16' not in config and 'fp16' not in config

    config = _build_model_config(monkeypatch, {
        'hf_model_type': 'deepseek_v41',
        'dsv4_version': 'v4.1'
    })
    assert config['bf16'] is True and config['fp16'] is False

    config = _build_model_config(monkeypatch, {
        'hf_model_type': 'deepseek_v41',
        'dsv4_version': 'v4.1'
    },
                                 mixed_precision='fp16')
    assert config['bf16'] is False and config['fp16'] is True


def test_cpu_initialization_disabled_only_for_fp4_param(monkeypatch):
    parsed = {'hf_model_type': 'deepseek_v41', 'masked_softmax_fusion': False}
    assert _build_model_config(monkeypatch, parsed)['use_cpu_initialization'] is True
    assert _build_model_config(monkeypatch, parsed, fp4_param=True)['use_cpu_initialization'] is False

# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import sys
from types import SimpleNamespace

from twinkle.patch.megatron_gdn_npu import patch_megatron_gdn


@pytest.fixture
def consumers(monkeypatch):
    core = SimpleNamespace(HAVE_FLA=False, chunk_gated_delta_rule=None)
    bridge = SimpleNamespace(chunk_gated_delta_rule=None)
    monkeypatch.setitem(sys.modules, 'megatron.core.ssm.gated_delta_net', core)
    bridge_path = 'mcore_bridge.model.modules.gated_delta_net'
    monkeypatch.delitem(sys.modules, bridge_path, raising=False)

    def lazy_import(name):
        if name == bridge_path:
            return bridge
        return sys.modules[name]

    monkeypatch.setattr('twinkle.patch.megatron_gdn_npu.import_module', lazy_import)
    return core, bridge


@pytest.mark.parametrize('already_bound', [None, 0, 1])
def test_bind_only_missing_fla_imports(monkeypatch, consumers, already_bound):
    conv, norm, rule = object(), object(), object()
    monkeypatch.setitem(sys.modules, 'fla.modules.causal_conv1d', SimpleNamespace(causal_conv1d=conv))
    monkeypatch.setitem(sys.modules, 'fla.modules.norm.l2norm', SimpleNamespace(l2norm=norm))
    monkeypatch.setitem(sys.modules, 'fla.ops.gated_delta_rule', SimpleNamespace(chunk_gated_delta_rule=rule))
    existing = object()
    if already_bound is not None:
        consumers[already_bound].chunk_gated_delta_rule = existing
        consumers[0].HAVE_FLA = already_bound == 0
    patch_megatron_gdn()
    patch_megatron_gdn()
    assert consumers[0].HAVE_FLA
    for index, module in enumerate(consumers):
        if index == already_bound:
            assert module.chunk_gated_delta_rule is existing
        else:
            assert module.causal_conv1d is conv
            assert module.l2norm is norm
            assert module.chunk_gated_delta_rule is rule


def test_missing_fla_does_not_install_substitutes(monkeypatch, consumers):
    monkeypatch.setitem(sys.modules, 'fla.modules.norm.l2norm', SimpleNamespace(l2norm=object()))
    monkeypatch.setitem(sys.modules, 'fla.modules.causal_conv1d', None)
    monkeypatch.setitem(sys.modules, 'fla.modules.convolution', None)
    patch_megatron_gdn()
    assert not consumers[0].HAVE_FLA
    assert all(module.chunk_gated_delta_rule is None for module in consumers)

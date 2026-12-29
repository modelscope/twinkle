# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from twinkle.patch import megatron_gdn_npu as gdn


def legacy(query, key, value, g, beta, scale=None, chunk_size=64, initial_state=None,
           output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None, head_first=False):
    return query, key, use_qk_l2norm_in_kernel, cu_seqlens, chunk_size


def modern(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
           use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
           state_v_first=False, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, cp_context=None, **kwargs):
    return q, k, use_qk_l2norm_in_kernel, cu_seqlens_cpu, kwargs['chunk_size']


@pytest.fixture
def install(monkeypatch):
    # Only the optional packages are stand-ins. Exercise the real bridge assignments and wrapper.
    bridge = SimpleNamespace()
    manager = Mock(patches_info={})
    manager.register_patch.side_effect = lambda target, fn: manager.patches_info.update({target: Mock(patch_func=fn)})
    monkeypatch.setattr(gdn, '_ORIGINAL_CHUNK_GATED_DELTA_RULE', None)
    monkeypatch.setitem(sys.modules, 'mcore_bridge.model.modules', SimpleNamespace(gated_delta_net=bridge))
    monkeypatch.setitem(sys.modules, 'megatron_adaptor.patches.patch_manager', SimpleNamespace(PatchesManager=manager))

    def apply(rule, native=True):
        fallback = SimpleNamespace(_npu_chunk_gated_delta_rule=rule, _npu_causal_conv1d=object(),
                                   _npu_l2norm=lambda x: torch.nn.functional.normalize(x, dim=-1, eps=1e-6))
        monkeypatch.setitem(sys.modules, 'megatron_adaptor.patches.megatron', SimpleNamespace(gdn_packed_seq=fallback))
        if not native:
            monkeypatch.setattr(gdn, '_needs_torch_gdn', lambda: False)
            bridge.l2norm = fallback._npu_l2norm
            manager.patches_info['fla.modules.l2norm.l2norm'] = Mock(patch_func=bridge.l2norm)
        gdn.patch_megatron_gdn(native_gdn=native)
        return bridge

    return apply


@pytest.mark.parametrize('dtype,native', [(torch.float32, True), (torch.bfloat16, True), (torch.float32, False)])
def test_bridge_qk_normalization(install, dtype, native):
    bridge = install(legacy, native)
    x = torch.tensor([[0., 0.], [1e-5, 0.], [3., 4.]], dtype=dtype, requires_grad=True)
    actual = bridge.l2norm(x)
    reference = x.detach().double().requires_grad_()
    expected = reference / torch.sqrt((reference ** 2).sum(-1, keepdim=True) + 1e-6)
    # FP64 oracle rounded to the input dtype. Allow FP32 reduction and reciprocal rounding.
    torch.testing.assert_close(actual, expected.to(dtype), rtol=2e-6, atol=1e-7)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, reference.grad.to(dtype), rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize('rule', [legacy, modern])
def test_delta_rule_call_contract(install, rule):
    bridge = install(rule)
    q, k = torch.tensor([1e-5, 0.]), torch.tensor([0., -1e-5])
    offsets = None if rule is legacy else torch.tensor([0, 1])
    if rule is legacy:
        result = bridge.chunk_gated_delta_rule(q, k, q, 0, 1, None, 32, None, False, True, offsets)
    else:
        result = bridge.chunk_gated_delta_rule(q=q, k=k, v=q, g=0, beta=1, use_qk_l2norm_in_kernel=True,
                                              cu_seqlens=offsets, cu_seqlens_cpu=offsets, chunk_size=32)
    for actual, source in zip(result[:2], (q, k)):
        torch.testing.assert_close(actual, source / (1e-10 + 1e-6)**0.5)
    assert result[2] is False and result[3] is offsets and result[4] == 32
    bypass = bridge.chunk_gated_delta_rule(q, k, q, g=0, beta=1, chunk_size=16)
    assert bypass[0] is q and bypass[1] is k and bypass[4] == 16


def test_unknown_delta_rule_is_rejected(install):
    with pytest.raises(RuntimeError, match='Unsupported MegatronAdaptor GDN signature'):
        install(lambda q, k, v, g, beta: None)

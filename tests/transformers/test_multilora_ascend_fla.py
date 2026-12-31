# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from twinkle import Platform
from twinkle.kernel import kernelize, select_kernel_ops
from twinkle.kernel.ops import fla
from twinkle.kernel.ops.fla import npu
from twinkle.model.transformers.strategy import sequence_parallel as sp
from twinkle.model.transformers.strategy.sequence_parallel import linear_attention_sp
from twinkle.patch.gdn_padding_free import GatedDeltaNetPaddingFreePatch


@pytest.fixture
def tiny_model():
    pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        linear_key_head_dim=2, linear_value_head_dim=2, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_conv_kernel_dim=4, layer_types=['linear_attention'],
    )
    return Qwen3_5ForCausalLM(config)


@pytest.fixture
def fake_ascend(monkeypatch):
    # transformers>=5.20 resolves these modeling globals to fla/causal_conv1d accelerator
    # kernels at import; unwrap to the torch reference so CPU tensors run the reference path.
    if importlib.util.find_spec('transformers.models.qwen3_5.modeling_qwen3_5') is not None:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
        for name in ('causal_conv1d_fn', 'causal_conv1d_update',
                     'torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule'):
            fn = getattr(hf, name, None)
            if fn is not None and hasattr(fn, '__wrapped__'):
                monkeypatch.setattr(hf, name, inspect.unwrap(fn))
    monkeypatch.setenv('TWINKLE_NPU_FLA', '1')
    monkeypatch.setattr(Platform, 'device_prefix', lambda: 'npu')
    monkeypatch.setattr(fla, 'is_npu_available', lambda: (True, None))
    monkeypatch.setattr(fla, 'exists', lambda _: True)
    monkeypatch.setattr(npu, '_import_optional', lambda _: object())
    monkeypatch.setattr(npu, 'is_npu_tensor', lambda _: True)
    calls = []

    def conv(*, x, weight, bias, activation, cu_seqlens=None, backend='triton', **kwargs):
        assert x.shape[-1] == weight.shape[0]
        assert backend == 'triton'
        calls.append(('conv', x.detach(), cu_seqlens))
        y = F.conv1d(x.transpose(1, 2), weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1,
                     groups=x.shape[-1])[..., :x.shape[1]].transpose(1, 2)
        return F.silu(y), None

    def chunk(q, k, v, *, cu_seqlens=None, **kwargs):
        calls.append(('chunk', q.detach(), cu_seqlens))
        if 'g' not in kwargs:  # Minimal legacy callable fixture.
            return v, None
        if cu_seqlens is None:
            # Real HF torch reference for output and gradient parity.
            from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
            return torch_chunk_gated_delta_rule(q, k, v, **kwargs)
        return q + k + v, None

    monkeypatch.setattr(npu, 'load_npu_fla_ops', lambda: (conv, chunk))
    return calls


def _preserve_patches(monkeypatch, decoder):
    for cls in (type(decoder), type(decoder.linear_attn)):
        monkeypatch.setattr(cls, 'forward', cls.forward)
        for name in ('_twinkle_sp_linear_patched', '_twinkle_padding_free_cu_seqlens_patched',
                     '_twinkle_padding_free_gdn_patched'):
            monkeypatch.setattr(cls, name, False, raising=False)


def _install(model):
    kernelize(model, select_kernel_ops(['fla']))


def test_native_hf_forward_and_backward(tiny_model, fake_ascend, monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    decoder = tiny_model.model.layers[0]
    _preserve_patches(monkeypatch, decoder)
    layer = decoder.linear_attn
    other = type(layer)(tiny_model.config, 0)
    other.load_state_dict(layer.state_dict())
    # Equal sequence and channel extents are intentionally ambiguous by shape.
    x = torch.randn(2, layer.conv_dim, tiny_model.config.hidden_size, requires_grad=True)
    mask = torch.ones(x.shape[:2], dtype=torch.long)
    mask[0, -2:] = 0
    y_ref = other(x, attention_mask=mask)
    g_ref, = torch.autograd.grad(y_ref.square().mean(), x)
    global_api = not hasattr(layer, 'causal_conv1d_fn')
    conv_before, chunk_before = getattr(hf, 'causal_conv1d_fn', None), hf.torch_chunk_gated_delta_rule
    monkeypatch.setattr(hf, 'causal_conv1d_fn', conv_before, raising=False)  # restore the global swap

    _install(tiny_model)
    assert npu.apply_qwen3_5_fla(tiny_model) == 0
    # Transformers >=5.25 re-kernelizes on train()/eval() when `kernels` is installed;
    # the NPU FLA operators must survive mode transitions.
    tiny_model.train()
    tiny_model.eval()
    tiny_model.train()
    y = layer(x, attention_mask=mask)
    torch.testing.assert_close(y, y_ref)
    g, = torch.autograd.grad(y.square().mean(), x)
    torch.testing.assert_close(g, g_ref)
    # The module-global API only needs the convolution: HF routes the delta rule to fla itself.
    assert [call[0] for call in fake_ascend] == (['conv'] if global_api else ['conv', 'chunk'])
    assert not hasattr(other, '_twinkle_npu_fla_ops')
    assert 'forward' not in vars(layer)  # class-level wrappers such as Ulysses SP keep running
    assert hf.torch_chunk_gated_delta_rule is chunk_before
    if global_api:
        assert hf.causal_conv1d_fn.__wrapped__ is conv_before

    if global_api:
        from transformers.cache_utils import DynamicCache

        hook_calls = []
        monkeypatch.setattr(
            layer.conv1d, '_hf_hook',
            SimpleNamespace(pre_forward=lambda _: hook_calls.append('pre'),
                            post_forward=lambda *_: hook_calls.append('post')),
            raising=False,
        )
        layer(x, attention_mask=mask)
        assert hook_calls == ['pre', 'post']
        fake_ascend.clear()
        # The cache prefill convolves the cached and new states with FLA; the single-token step
        # keeps HF's causal_conv1d_update.
        with torch.no_grad():
            cache = DynamicCache(config=tiny_model.config)
            layer(x[:, :2], cache_params=cache)
            step = layer(x[:, 2:3], cache_params=cache)
        assert step.shape == x[:, 2:3].shape
        assert [call[0] for call in fake_ascend] == ['conv']

        from inspect import signature, unwrap

        if 'cache' in signature(unwrap(type(layer).forward)).parameters:
            fake_ascend.clear()
            with torch.no_grad():
                cache = DynamicCache(config=tiny_model.config)
                layer(x[:, :2], cache=cache)
                step = layer(x[:, 2:3], cache=cache)
            assert step.shape == x[:, 2:3].shape
            assert [call[0] for call in fake_ascend] == ['conv']

    fake_ascend.clear()
    monkeypatch.setattr(npu, 'is_npu_tensor', lambda _: False)
    torch.testing.assert_close(layer(x, attention_mask=mask), y_ref)
    assert fake_ascend == []


def test_legacy_instance_callables(fake_ascend, monkeypatch):
    class LegacyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(2, 2, 3, groups=2, padding=2)
            self.causal_conv1d_fn = None
            self.chunk_gated_delta_rule = lambda q, k, v: (v, None)
            self.act = F.silu

        def forward(self, x):
            if self.causal_conv1d_fn is not None:
                y = self.causal_conv1d_fn(
                    x=x, weight=self.conv1d.weight.squeeze(1), bias=self.conv1d.bias, activation='silu', seq_idx=None)
            else:
                y = self.act(self.conv1d(x)[..., :x.shape[-1]])
            qkv = y.transpose(1, 2).unsqueeze(2)
            return self.chunk_gated_delta_rule(qkv, qkv, qkv)[0]

    # Test the legacy API without requiring two Transformers versions in one environment.
    monkeypatch.setattr(npu, 'is_gated_delta_net', lambda layer: type(layer) is LegacyLayer)
    layer = LegacyLayer()
    assert npu.apply_qwen3_5_fla(layer) == 1
    x = torch.randn(1, 2, 4)
    expected = F.silu(layer.conv1d(x)[..., :4]).transpose(1, 2).unsqueeze(2)
    torch.testing.assert_close(layer(x), expected)
    assert [call[0] for call in fake_ascend] == ['conv', 'chunk']
    fake_ascend.clear()
    monkeypatch.setattr(npu, 'is_npu_tensor', lambda _: False)
    torch.testing.assert_close(layer(x), expected)
    assert fake_ascend == []


def test_gdn_patch_preserves_decoder_recomputation(tiny_model, fake_ascend, monkeypatch):
    # This checks the patch preserves reentrant-checkpoint recomputation (grad off then on), not
    # kernel numerics: run the torch reference path (fake_ascend) on CPU so it is deterministic and
    # does not depend on the real fla/causal_conv1d kernel's CUDA + channel-divisible-by-8 constraints,
    # which the tiny fixture model cannot satisfy.
    decoder = tiny_model.model.layers[0]
    _preserve_patches(monkeypatch, decoder)
    tiny_model.train()
    tiny_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
    GatedDeltaNetPaddingFreePatch()(tiny_model)

    calls = []
    decoder.linear_attn.register_forward_pre_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    x = torch.randn(1, 4, tiny_model.config.hidden_size, requires_grad=True)
    decoder(x, position_embeddings=None).sum().backward()
    # Reentrant checkpointing runs forward without grad, then replays it with grad.
    assert calls == [False, True]


def test_packed_native_and_ulysses_routes(tiny_model, fake_ascend, monkeypatch):
    decoder = tiny_model.model.layers[0]
    layer = decoder.linear_attn
    _preserve_patches(monkeypatch, decoder)
    monkeypatch.setattr(linear_attention_sp, 'iter_gated_delta_net_classes', lambda: iter([type(layer)]))
    # Simulate another host in the same worker installing the SP class wrapper first.
    sp.Qwen3_5GatedDeltaNetUlyssesPatch()(None, sequence_parallel=SimpleNamespace(rp_world_size=1))
    _install(tiny_model)
    GatedDeltaNetPaddingFreePatch()(tiny_model)

    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    x = torch.randn(1, 4, tiny_model.config.hidden_size)
    packed_output = decoder(x, position_embeddings=None, cu_seq_lens_q=cu)
    assert packed_output.shape == x.shape
    assert [call[0] for call in fake_ascend] == ['conv', 'chunk']
    assert fake_ascend[0][1].shape == (1, 4, layer.conv_dim)
    for _, _, offsets in fake_ascend:
        torch.testing.assert_close(offsets, cu)

    fake_ascend.clear()
    ctx = SimpleNamespace(
        world_size=2, sp_world_size=2, extra_kwargs={'padding_free': True},
        real_position_ids=torch.tensor([[0, 1, 0, 1]]), _extract_real_position_ids=lambda x: x,
        pad=lambda x, **kwargs: x,
    )
    # Mock only the collective boundary: 2 local tokens -> 4 tokens with half the heads.
    monkeypatch.setattr(linear_attention_sp, 'seq_to_head_shard', lambda x, _: x[:, :, :1].repeat(1, 2, 1, 1))
    monkeypatch.setattr(linear_attention_sp, 'head_to_seq_shard', lambda x, _: x[:, :2].repeat(1, 1, 2, 1))
    local_x = x[:, :2].clone().requires_grad_()
    result = layer(local_x, sequence_parallel_context=ctx)
    result.sum().backward()
    assert local_x.grad is not None
    assert [call[0] for call in fake_ascend] == ['conv', 'chunk']
    assert fake_ascend[0][1].shape == (1, 4, layer.conv_dim // 2)
    for _, _, offsets in fake_ascend:
        torch.testing.assert_close(offsets, cu)


@pytest.mark.parametrize('disabled', [True, False], ids=['disabled', 'missing'])
def test_npu_fallback_does_not_use_cuda_kernels(tiny_model, fake_ascend, monkeypatch, disabled):
    def unexpected(*args, **kwargs):
        pytest.fail('unexpected accelerator kernel')

    if disabled:
        monkeypatch.setenv('TWINKLE_NPU_FLA', '0')
    monkeypatch.setattr(npu, 'load_npu_fla_ops', unexpected if disabled else lambda: None)
    for name in ('_FLA_CAUSAL_CONV1D_FN', '_FLA_CHUNK_GATED_DELTA_RULE', '_CAUSAL_CONV1D_FN'):
        monkeypatch.setattr(linear_attention_sp, name, unexpected)

    decoder = tiny_model.model.layers[0]
    _preserve_patches(monkeypatch, decoder)
    _install(tiny_model)
    layer = decoder.linear_attn
    assert not hasattr(layer, '_twinkle_npu_fla_ops')
    x = torch.randn(1, 2, tiny_model.config.hidden_size)
    y_ref = layer(x)
    with pytest.warns(UserWarning, match='falling back to torch'):
        y = sp.Qwen3_5GatedDeltaNetUlyssesPatch._run_forward(layer, x)
    torch.testing.assert_close(y, y_ref)
    GatedDeltaNetPaddingFreePatch()(tiny_model)
    with pytest.raises(NotImplementedError, match='Packed GatedDeltaNet on Ascend'):
        layer(x, cu_seq_lens_q=torch.tensor([0, 1, 2], dtype=torch.int32))
    assert fake_ascend == []


@pytest.mark.skipif(importlib.util.find_spec('torch_npu') is None, reason='requires Ascend NPU (torch_npu)')
def test_npu_packed_sequences_stay_apart(monkeypatch):
    """With real FLA on NPU, a packed sequence must match the same sequence run on its own."""
    import torch_npu  # noqa: F401
    pytest.importorskip('fla')
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    monkeypatch.setenv('TWINKLE_NPU_FLA', '1')
    monkeypatch.setattr(hf, 'causal_conv1d_fn', getattr(hf, 'causal_conv1d_fn', None), raising=False)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_key_head_dim=64, linear_value_head_dim=64, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_conv_kernel_dim=4, layer_types=['linear_attention'],
    )
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(config).to('npu', torch.bfloat16)
    decoder = model.model.layers[0]
    _preserve_patches(monkeypatch, decoder)
    _install(model)
    assert npu.installed_fla_ops(decoder.linear_attn) is not None
    GatedDeltaNetPaddingFreePatch()(model)

    first, second = 48, 80
    x = torch.randn(1, first + second, config.hidden_size, device='npu', dtype=torch.bfloat16)
    cu = torch.tensor([0, first, first + second], dtype=torch.int32, device='npu')
    with torch.no_grad():
        packed = decoder(x, position_embeddings=None, cu_seq_lens_q=cu)
        alone = decoder(x[:, first:].contiguous(), position_embeddings=None)
    torch.testing.assert_close(packed[:, first:].float(), alone.float(), rtol=0, atol=1e-2)

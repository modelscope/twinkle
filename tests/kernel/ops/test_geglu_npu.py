# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from twinkle.kernel.ops.geglu.npu import npu_geglu_forward, right_padded_batch


class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_activation='gelu_pytorch_tanh')
        self.act_fn = nn.GELU(approximate='tanh')
        self.gate_proj = nn.Linear(16, 32, bias=False)
        self.up_proj = nn.Linear(16, 32, bias=False)
        self.down_proj = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@pytest.mark.parametrize('device', ['cpu', 'npu'])
@pytest.mark.parametrize('dtype,amp', [(torch.float32, False), (torch.bfloat16, False), (torch.float32, True)])
def test_compact_matches_mlp(device, dtype, amp):
    if device == 'npu':
        pytest.importorskip('torch_npu')
        if not torch.npu.is_available():
            pytest.skip('NPU unavailable')
    torch.manual_seed(42)
    mlp = MLP().to(device=device, dtype=dtype)
    x = torch.randn(3, 8, 16, device=device, dtype=dtype, requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        expected = mlp(x)
        with right_padded_batch([0, 3, 8], 8, device, check_padding_grad=True):
            actual = npu_geglu_forward(mlp, x)
    grad = torch.randn_like(expected)
    grad[0] = 0
    grad[1, 3:] = 0
    inputs = (x, *mlp.parameters())
    rtol, atol = (1.6e-2, 1e-2) if expected.dtype == torch.bfloat16 else (1e-4, 1e-5)
    got = (actual, *torch.autograd.grad(actual, inputs, grad))
    ref = (expected, *torch.autograd.grad(expected, inputs, grad))
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


def test_compact_saves_valid_rows_and_checks_padding():
    from twinkle.kernel.ops.geglu.npu import _CompactGeGLU
    gate = torch.randn(2, 5, 16, requires_grad=True)
    up = torch.randn_like(gate, requires_grad=True)
    out = _CompactGeGLU.apply(gate, up, torch.tensor([0, 5, 6]), (1, 2))
    assert all(t.shape == (3, 16) for t in out.grad_fn.saved_tensors[:3])
    with pytest.raises(RuntimeError, match='Nonzero GeGLU gradient'):
        out.sum().backward()


def test_registry_and_full_length_batch():
    from twinkle.kernel.registry import get_op
    assert get_op('geglu').implementations['npu'].load(None) is npu_geglu_forward
    mlp = MLP()
    x = torch.randn(2, 5, 16)
    with right_padded_batch([5, 5], 5, x.device):
        torch.testing.assert_close(npu_geglu_forward(mlp, x), mlp(x))


def test_mixed_projection_dtypes_preserve_promotion():
    mlp = MLP()
    x = torch.randn(2, 5, 16, requires_grad=True)
    hook = mlp.gate_proj.register_forward_hook(lambda module, args, gate: gate.to(torch.bfloat16))
    try:
        expected = mlp(x)
        with right_padded_batch([2, 4], 5, x.device):
            actual = npu_geglu_forward(mlp, x)
    finally:
        hook.remove()
    torch.testing.assert_close(actual, expected)
    inputs = (x, *mlp.parameters())
    for a, b in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('device', ['cpu', 'npu'])
def test_gemma3_kernelize_enters_compact(device, monkeypatch):
    from unittest.mock import patch

    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP

    from twinkle.kernel import KernelChoice, kernelize
    from twinkle.kernel.ops.geglu.npu import _CompactGeGLU

    impl = npu_geglu_forward
    if device == 'npu':
        pytest.importorskip('torch_npu')
        if not torch.npu.is_available():
            pytest.skip('NPU unavailable')
        impl = KernelChoice(op='geglu', backends=('npu',))

    cfg = Gemma3TextConfig(hidden_size=32, intermediate_size=64, hidden_activation='gelu_pytorch_tanh')
    mlp = Gemma3MLP(cfg).to(device)
    x = torch.randn(2, 8, 32, device=device, requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        expected = mlp(x)
        # kernelize 会修改 Gemma3MLP 类的 forward 方法，先用 monkeypatch 记录原方法，测试结束后自动恢复。
        monkeypatch.setattr(Gemma3MLP, 'forward', Gemma3MLP.forward)
        kernelize(mlp, {f'{Gemma3MLP.__module__}.Gemma3MLP.forward': impl})
        assert Gemma3MLP.forward is npu_geglu_forward
        with right_padded_batch([3, 8], 8, device, check_padding_grad=True):
            with patch.object(_CompactGeGLU, 'apply', wraps=_CompactGeGLU.apply) as compact:
                actual = mlp(x)
            compact.assert_called_once()
    grad = torch.randn_like(expected)
    grad[0, 3:] = 0
    inputs = (x, *mlp.parameters())
    got = (actual, *torch.autograd.grad(actual, inputs, grad))
    ref = (expected, *torch.autograd.grad(expected, inputs, grad))
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1.6e-2, atol=1e-2)

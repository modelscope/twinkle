import pytest
import torch
import torch.nn as nn

try:
    import torch_npu  # noqa: F401
    _NPU_OK = True
except ImportError:
    _NPU_OK = False


def test_imports():
    """NpuRMSNorm and npu_gated_rms_norm_forward import without torch_npu."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, npu_gated_rms_norm_forward
    assert NpuRMSNorm is not None
    assert callable(npu_gated_rms_norm_forward)


def test_npu_rmsnorm_has_no_init():
    """Class-replacement contract: NpuRMSNorm and subclasses must not define __init__."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, NpuRMSNormGemma4, NpuRMSNormZeroCentered
    for cls in (NpuRMSNorm, NpuRMSNormZeroCentered, NpuRMSNormGemma4):
        assert '__init__' not in cls.__dict__


def test_npu_rmsnorm_target_dispatch():
    from twinkle.kernel.ops.rms_norm import _npu_rms_norm_load
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, NpuRMSNormGemma4, NpuRMSNormZeroCentered

    assert _npu_rms_norm_load('transformers.models.gemma.modeling_gemma.GemmaRMSNorm') is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load('transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm') is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load('transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm') is NpuRMSNormGemma4
    assert _npu_rms_norm_load('transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5RMSNorm') is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load('transformers.models.qwen4_moe.modeling_qwen4_moe.Qwen4MoeTextRMSNorm') is (
        NpuRMSNormZeroCentered
    )
    assert _npu_rms_norm_load('transformers.models.llama.modeling_llama.LlamaRMSNorm') is NpuRMSNorm
    assert _npu_rms_norm_load(None) is NpuRMSNorm


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_rmsnorm_forward_runs_on_npu():
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm

    class _Orig(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(8))
            self.variance_epsilon = 1e-6

    m = _Orig().to('npu')
    m.__class__ = NpuRMSNorm
    x = torch.randn(2, 8, device='npu')
    y = m(x)
    assert y.shape == (2, 8)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_rmsnorm_matches_torch_reference():
    """Numerical parity: npu_rms_norm output ~= x * rsqrt(mean(x^2)+eps) * weight."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm

    class _Orig(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64))
            self.variance_epsilon = 1e-6

    m = _Orig().to('npu')
    m.__class__ = NpuRMSNorm
    x = torch.randn(4, 64, device='npu')
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * m.weight
    torch.testing.assert_close(m(x), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_rmsnorm_gemma_and_gemma4_parity(dtype):
    """Forward + backward parity against real HF GemmaRMSNorm (+1 offset) and Gemma4RMSNorm (with/without scale)."""
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNormGemma4, NpuRMSNormZeroCentered

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    cases = [
        (GemmaRMSNorm(64), NpuRMSNormZeroCentered),
        (Gemma4RMSNorm(64, with_scale=True), NpuRMSNormGemma4),
        (Gemma4RMSNorm(64, with_scale=False), NpuRMSNormGemma4),
    ]
    for orig, repl_cls in cases:
        torch.manual_seed(0)
        if getattr(orig, 'weight', None) is not None:
            with torch.no_grad():
                orig.weight.copy_(torch.randn_like(orig.weight) * 0.2)
        orig = orig.to(device='npu', dtype=dtype)
        x = torch.randn(2, 8, 64, device='npu', dtype=dtype)
        dy = torch.randn_like(x)

        xr = x.clone().requires_grad_(True)
        yr = orig(xr)
        yr.backward(dy)
        ref_wgrad = orig.weight.grad.clone() if getattr(orig, 'weight', None) is not None else None
        orig.zero_grad()

        orig.__class__ = repl_cls
        xn = x.clone().requires_grad_(True)
        yn = orig(xn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
        if ref_wgrad is not None:
            torch.testing.assert_close(orig.weight.grad, ref_wgrad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_rmsnorm_qwen4_moe_grouped_and_gated_parity(dtype):
    """Forward + backward parity for Qwen4-MoE grouped RMSNorm and non-SiLU Gated RMSNorm."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNormZeroCentered, npu_gated_rms_norm_forward

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (5e-2, 5e-2)
    torch.manual_seed(1)

    class _Qwen4GroupedNorm(nn.Module):
        def __init__(self, hidden_size, group_size, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.group_size = group_size
            self.weight = nn.Parameter(torch.randn(hidden_size) * 0.1)

        def forward(self, x):
            xf = x.float().reshape(*x.shape[:-1], -1, self.group_size)
            out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).flatten(-2)
            return (out * (1.0 + self.weight.float())).type_as(x)

    gm = _Qwen4GroupedNorm(256, group_size=64).to(device='npu', dtype=dtype)
    x = torch.randn(2, 8, 256, device='npu', dtype=dtype)
    dy = torch.randn_like(x)
    xr = x.clone().requires_grad_(True)
    yr = gm(xr)
    yr.backward(dy)
    ref_wgrad = gm.weight.grad.clone()
    gm.zero_grad()

    gm.__class__ = NpuRMSNormZeroCentered
    xn = x.clone().requires_grad_(True)
    yn = gm(xn)
    yn.backward(dy)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gm.weight.grad, ref_wgrad, rtol=rtol, atol=atol)

    class _Qwen4GatedNorm(nn.Module):
        def __init__(self, hidden_size, activation='sigmoid', eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps
            self.activation = activation

        def forward(self, h, gate):
            h_f = h.float()
            out = self.weight * (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(
                h.dtype)
            return (out * torch.sigmoid(gate.float())).to(h.dtype)

    gn = _Qwen4GatedNorm(64, activation='sigmoid').to(device='npu', dtype=dtype)
    xh = torch.randn(2, 8, 64, device='npu', dtype=dtype)
    gate = torch.randn_like(xh)
    dh = torch.randn_like(xh)
    xhr, gr = xh.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yhr = gn(xhr, gr)
    yhr.backward(dh)
    gn.zero_grad()
    xhn, gn_gate = xh.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yhn = npu_gated_rms_norm_forward(gn, xhn, gn_gate)
    yhn.backward(dh)
    torch.testing.assert_close(yhn, yhr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xhn.grad, xhr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gn_gate.grad, gr.grad, rtol=rtol, atol=atol)

import importlib.util
import sys
import types

import pytest
import torch
import torch.nn as nn


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _install_fake_torch_npu(monkeypatch):
    """Install a CPU fake torch_npu enforcing CANN's strict dtype/shape contracts."""
    calls: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    def _npu_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6):
        if x.dtype != weight.dtype:
            raise RuntimeError(f"npu_rms_norm dtype mismatch: input={x.dtype}, weight={weight.dtype}")
        if x.shape[-1] != weight.shape[-1]:
            raise RuntimeError(f"npu_rms_norm shape mismatch: input={tuple(x.shape)}, weight={tuple(weight.shape)}")
        calls.append((x.detach().clone(), weight.detach().clone(), epsilon))
        rstd = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + epsilon)
        out = (x.float() * rstd).to(x.dtype) * weight
        return out, rstd

    spec = importlib.util.spec_from_loader("torch_npu", loader=None)
    fake = types.ModuleType("torch_npu")
    fake.__spec__ = spec
    fake.npu_rms_norm = _npu_rms_norm
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    return calls


def test_imports():
    """NpuRMSNorm and npu_gated_rms_norm_forward import without torch_npu."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, npu_gated_rms_norm_forward

    assert NpuRMSNorm is not None
    assert callable(npu_gated_rms_norm_forward)


def test_npu_rmsnorm_has_no_init():
    """Class-replacement contract: NpuRMSNorm and subclasses must not define __init__."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, NpuRMSNormGemma4, NpuRMSNormZeroCentered

    for cls in (NpuRMSNorm, NpuRMSNormZeroCentered, NpuRMSNormGemma4):
        assert "__init__" not in cls.__dict__


def test_npu_rmsnorm_target_dispatch():
    from twinkle.kernel.ops.rms_norm import _npu_rms_norm_load
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm, NpuRMSNormGemma4, NpuRMSNormZeroCentered

    assert _npu_rms_norm_load("transformers.models.gemma.modeling_gemma.GemmaRMSNorm") is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load("transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm") is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load("transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm") is NpuRMSNormGemma4
    assert _npu_rms_norm_load("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5RMSNorm") is NpuRMSNormZeroCentered
    assert _npu_rms_norm_load("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5VisionRMSNorm") is NpuRMSNorm
    assert _npu_rms_norm_load("transformers.models.qwen4_moe.modeling_qwen4_moe.Qwen4MoeTextRMSNorm") is (
        NpuRMSNormZeroCentered
    )
    assert _npu_rms_norm_load("transformers.models.llama.modeling_llama.LlamaRMSNorm") is NpuRMSNorm
    assert _npu_rms_norm_load(None) is NpuRMSNorm


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_npu_rmsnorm_standard_and_gemma4_cpu_forward_backward(monkeypatch, with_scale, input_dtype):
    """CPU forward+backward parity with fp32 weights under mixed precision (Gemma4 & Llama)."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNormGemma4

    _install_fake_torch_npu(monkeypatch)
    torch.manual_seed(0)

    # Keep weight in fp32 while activation can be bf16 (autocast / FSDP fp32 master weight case).
    orig = Gemma4RMSNorm(64, with_scale=with_scale)
    if with_scale:
        with torch.no_grad():
            orig.weight.copy_(torch.randn_like(orig.weight) * 0.3 + 1.0)
    x = torch.randn(2, 6, 64, dtype=input_dtype)
    dy = torch.randn_like(x)

    xr = x.clone().requires_grad_(True)
    yr = orig(xr)
    yr.backward(dy)
    ref_wgrad = orig.weight.grad.clone() if with_scale else None
    orig.zero_grad()

    orig.__class__ = NpuRMSNormGemma4
    xn = x.clone().requires_grad_(True)
    yn = orig(xn)
    assert yn.dtype == input_dtype
    yn.backward(dy)

    rtol, atol = (1e-5, 1e-5) if input_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    if with_scale:
        torch.testing.assert_close(orig.weight.grad, ref_wgrad, rtol=rtol, atol=atol)


def test_npu_rmsnorm_zero_centered_bf16_ulp_and_fp32_addition(monkeypatch):
    """Zero-centered scale must compute (1.0 + weight.float()).to(target_dtype), avoiding double-rounding."""
    from twinkle.kernel.ops.rms_norm import npu as rms_npu

    calls = _install_fake_torch_npu(monkeypatch)
    monkeypatch.setattr(rms_npu, "_FORCE_FP32", False)

    class _ZeroCentered(nn.Module):
        def __init__(self, init_val: float):
            super().__init__()
            self.eps = 1e-6
            self.weight = nn.Parameter(torch.full((16,), init_val, dtype=torch.float32))

    # 0.00391 > 0.5 ULP of 1.0 in bf16 (0.00390625), but 0.00391.to(bf16) rounds DOWN to 0.00390625,
    # making `1.0 + w.to(bf16)` round-to-even back to 1.0! `(1.0 + w.float()).to(bf16)` yields 1.0078125.
    # Similarly for -0.00196 (below 1.0, half-ULP is 0.001953125): `(1.0 + w.float()).to(bf16)` yields 0.99609375.
    for init_val, expected_scale in ((0.00391, 1.0078125), (-0.00196, 0.99609375)):
        calls.clear()
        mod = _ZeroCentered(init_val)
        mod.__class__ = rms_npu.NpuRMSNormZeroCentered
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
        y = mod(x)
        assert y.dtype == torch.bfloat16
        assert len(calls) == 1
        passed_scale = calls[0][1]
        assert passed_scale.dtype == torch.bfloat16
        torch.testing.assert_close(
            passed_scale,
            torch.full_like(passed_scale, expected_scale),
            rtol=0.0,
            atol=0.0,
        )
        y.sum().backward()
        assert x.grad is not None and mod.weight.grad is not None

    # Under _FORCE_FP32=True, even |w|=0.001 < 0.0039 stays exact in fp32.
    monkeypatch.setattr(rms_npu, "_FORCE_FP32", True)
    calls.clear()
    mod_small = _ZeroCentered(0.001)
    mod_small.__class__ = rms_npu.NpuRMSNormZeroCentered
    x_bf16 = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = mod_small(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    assert calls[0][1].dtype == torch.float32
    torch.testing.assert_close(calls[0][1], torch.full((16,), 1.001, dtype=torch.float32), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_npu_rmsnorm_qwen4_grouped_cpu_forward_backward_and_small_weight(monkeypatch, input_dtype, weight_dtype):
    """Qwen4MoeTextRMSNorm grouped path: mixed precision, backward parity, and small |w| < 0.0039 preservation."""
    from twinkle.kernel.ops.rms_norm import npu as rms_npu

    _install_fake_torch_npu(monkeypatch)
    monkeypatch.setattr(rms_npu, "_FORCE_FP32", False)
    torch.manual_seed(1)

    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

        norm_cls = Qwen4MoeTextRMSNorm
    except ImportError:

        class _Qwen4GroupedNorm(nn.Module):
            def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.zeros(hidden_size))
                self.group_size = group_size

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                xf = x.float().reshape(*x.shape[:-1], -1, self.group_size)
                out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).flatten(-2)
                return (out * (1.0 + self.weight.float())).type_as(x)

        norm_cls = _Qwen4GroupedNorm

    gm = norm_cls(128, group_size=32, eps=1e-6)
    with torch.no_grad():
        # Include small weights |w| < 0.0039 alongside normal scale deltas.
        gm.weight.data = (torch.randn(128) * 0.1).to(weight_dtype)
        gm.weight.data[:32] = torch.tensor(0.002, dtype=weight_dtype)

    x = torch.randn(2, 6, 128, dtype=input_dtype)
    dy = torch.randn_like(x)

    xr = x.clone().requires_grad_(True)
    yr = gm(xr)
    yr.backward(dy)
    ref_wgrad = gm.weight.grad.clone()
    gm.zero_grad()

    gm.__class__ = rms_npu.NpuRMSNormZeroCentered
    xn = x.clone().requires_grad_(True)
    yn = gm(xn)
    assert yn.dtype == input_dtype
    yn.backward(dy)

    rtol, atol = (1e-4, 1e-4) if input_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gm.weight.grad, ref_wgrad, rtol=rtol, atol=atol)

    # Anti-truncation check for bf16 small weight |w|=0.003 < 0.0039 in grouped branch:
    # For x with norm[0] = 1.515625 (ULP=0.0078125), 1.515625 * (1 + 0.003) = 1.52017 -> bf16 1.5234375,
    # whereas truncating (1 + 0.003) to bf16 1.0 before multiply would yield 1.515625.
    if input_dtype == torch.bfloat16 and weight_dtype == torch.bfloat16:
        gm_zero = norm_cls(32, group_size=16, eps=1e-6).to(torch.bfloat16)
        gm_small = norm_cls(32, group_size=16, eps=1e-6).to(torch.bfloat16)
        with torch.no_grad():
            gm_zero.weight.zero_()
            gm_small.weight.fill_(0.003)
        gm_zero.__class__ = rms_npu.NpuRMSNormZeroCentered
        gm_small.__class__ = rms_npu.NpuRMSNormZeroCentered
        x_probe = torch.ones(1, 1, 32, dtype=torch.bfloat16)
        x_probe[..., :4] = 2.0
        y_zero = gm_zero(x_probe)
        y_small = gm_small(x_probe)
        assert not torch.equal(y_small[..., :4], y_zero[..., :4]), (
            "Grouped NpuRMSNormZeroCentered truncated |w|=0.003 (< 0.0039) to 1.0 in bf16"
        )


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("force_fp32", [False, True])
def test_npu_gated_rms_norm_mixed_precision_forward_backward(monkeypatch, input_dtype, activation, force_fp32):
    """P1 regression: npu_gated_rms_norm_forward must cast fp32 weight to input_dtype under mixed precision."""
    from twinkle.kernel.ops.rms_norm import npu as rms_npu

    _install_fake_torch_npu(monkeypatch)
    monkeypatch.setattr(rms_npu, "_FORCE_FP32", force_fp32)
    torch.manual_seed(2)

    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

        gn = Qwen4MoeTextRMSNormGated(64, eps=1e-6, activation=activation)
    except ImportError:
        from transformers.activations import ACT2FN

        class _GatedNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(64))
                self.variance_epsilon = 1e-6
                self.activation = activation

            def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                dtype = hidden_states.dtype
                h = hidden_states.to(torch.float32)
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                h = self.weight * h.to(dtype)
                h = h * ACT2FN[self.activation](gate.to(torch.float32))
                return h.to(dtype)

        gn = _GatedNorm()

    # Mixed precision: weight stays fp32 (autocast / FSDP fp32 norm params) while activations are bf16/fp16.
    with torch.no_grad():
        gn.weight.copy_(torch.randn(64, dtype=torch.float32) * 0.25 + 1.0)
    assert gn.weight.dtype == torch.float32

    x = torch.randn(2, 6, 64, dtype=input_dtype)
    gate = torch.randn(2, 6, 64, dtype=input_dtype)
    dy = torch.randn_like(x)

    xr, gr = x.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yr = gn(xr, gr)
    yr.backward(dy)
    ref_wgrad = gn.weight.grad.clone()
    gn.zero_grad()

    xn, gn_gate = x.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yn = rms_npu.npu_gated_rms_norm_forward(gn, xn, gn_gate)
    assert yn.dtype == input_dtype
    yn.backward(dy)

    rtol, atol = (3e-2, 3e-2) if input_dtype == torch.bfloat16 else (1e-2, 1e-2)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gn_gate.grad, gr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gn.weight.grad, ref_wgrad, rtol=rtol, atol=atol)

    # Also verify gate=None path under mixed precision.
    y_no_gate = rms_npu.npu_gated_rms_norm_forward(gn, x, gate=None)
    assert y_no_gate.dtype == input_dtype


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
def test_npu_rmsnorm_forward_runs_on_npu():
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm

    class _Orig(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(8))
            self.variance_epsilon = 1e-6

    m = _Orig().to("npu")
    m.__class__ = NpuRMSNorm
    x = torch.randn(2, 8, device="npu")
    y = m(x)
    assert y.shape == (2, 8)


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
def test_npu_rmsnorm_matches_torch_reference():
    """Numerical parity: npu_rms_norm output ~= x * rsqrt(mean(x^2)+eps) * weight."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNorm

    class _Orig(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64))
            self.variance_epsilon = 1e-6

    m = _Orig().to("npu")
    m.__class__ = NpuRMSNorm
    x = torch.randn(4, 64, device="npu")
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * m.weight
    torch.testing.assert_close(m(x), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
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
        if getattr(orig, "weight", None) is not None:
            with torch.no_grad():
                orig.weight.copy_(torch.randn_like(orig.weight) * 0.2)
        orig = orig.to(device="npu", dtype=dtype)
        x = torch.randn(2, 8, 64, device="npu", dtype=dtype)
        dy = torch.randn_like(x)

        xr = x.clone().requires_grad_(True)
        yr = orig(xr)
        yr.backward(dy)
        ref_wgrad = orig.weight.grad.clone() if getattr(orig, "weight", None) is not None else None
        orig.zero_grad()

        orig.__class__ = repl_cls
        xn = x.clone().requires_grad_(True)
        yn = orig(xn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
        if ref_wgrad is not None:
            torch.testing.assert_close(orig.weight.grad, ref_wgrad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_rmsnorm_qwen4_moe_grouped_and_gated_parity(dtype):
    """Forward + backward parity on real Ascend NPU for Qwen4-MoE grouped RMSNorm and Gated RMSNorm."""
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNormZeroCentered, npu_gated_rms_norm_forward

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (5e-2, 5e-2)
    torch.manual_seed(1)

    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm, Qwen4MoeTextRMSNormGated

        gm = Qwen4MoeTextRMSNorm(256, group_size=64, eps=1e-6)
        with torch.no_grad():
            gm.weight.copy_(torch.randn(256) * 0.1)
        gn = Qwen4MoeTextRMSNormGated(64, eps=1e-6, activation="sigmoid")
    except ImportError:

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

        class _Qwen4GatedNorm(nn.Module):
            def __init__(self, hidden_size, activation="sigmoid", eps=1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
                self.variance_epsilon = eps
                self.activation = activation

            def forward(self, h, gate):
                h_f = h.float()
                out = self.weight * (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(
                    h.dtype
                )
                return (out * torch.sigmoid(gate.float())).to(h.dtype)

        gm = _Qwen4GroupedNorm(256, group_size=64)
        gn = _Qwen4GatedNorm(64, activation="sigmoid")

    gm = gm.to(device="npu", dtype=dtype)
    x = torch.randn(2, 8, 256, device="npu", dtype=dtype)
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

    # Also verify mixed precision (fp32 weight + bf16/fp32 activation) on real NPU.
    gn = gn.to(device="npu", dtype=torch.float32)
    xh = torch.randn(2, 8, 64, device="npu", dtype=dtype)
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

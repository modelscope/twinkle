import importlib.util
import inspect
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _install_fake_torch_npu_swiglu(monkeypatch):
    def _npu_swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if x.shape[dim] % 2 != 0:
            raise RuntimeError(f"npu_swiglu expects even dim size, got {x.shape[dim]}")
        gate, up = x.chunk(2, dim=dim)
        return F.silu(gate) * up

    spec = importlib.util.spec_from_loader("torch_npu", loader=None)
    fake = types.ModuleType("torch_npu")
    fake.__spec__ = spec
    fake.npu_swiglu = _npu_swiglu
    monkeypatch.setitem(sys.modules, "torch_npu", fake)


def test_swiglu_imports():
    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    assert callable(npu_swiglu_forward)


def test_swiglu_signature():
    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    params = list(inspect.signature(npu_swiglu_forward).parameters)
    assert params == ["self", "hidden_state"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_swiglu_separate_fused_and_mixtral_w1w2w3_cpu_forward_backward(monkeypatch, dtype):
    """CPU forward+backward parity for Llama (gate/up/down), Phi3/Glm4 (gate_up_proj), and Mixtral 4.x (w1/w2/w3)."""
    from transformers import Glm4Config, LlamaConfig, Phi3Config
    from transformers.models.glm4.modeling_glm4 import Glm4MLP
    from transformers.models.llama.modeling_llama import LlamaMLP
    from transformers.models.phi3.modeling_phi3 import Phi3MLP

    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    _install_fake_torch_npu_swiglu(monkeypatch)

    class _Mixtral4xMLP(nn.Module):
        """Transformers 4.x MixtralBlockSparseTop2MLP projection layout: w1 (gate), w3 (up), w2 (down)."""

        def __init__(self, hidden_size: int = 32, intermediate_size: int = 64):
            super().__init__()
            self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
            self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(hidden_states)) * self.w3(hidden_states))

    mlps = [
        LlamaMLP(LlamaConfig(hidden_size=32, intermediate_size=64)),
        Phi3MLP(Phi3Config(hidden_size=32, intermediate_size=64)),
        Glm4MLP(Glm4Config(hidden_size=32, intermediate_size=64)),
        _Mixtral4xMLP(32, 64),
    ]
    rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    for mlp in mlps:
        torch.manual_seed(0)
        mlp = mlp.to(dtype=dtype)
        x = torch.randn(2, 6, 32, dtype=dtype)
        dy = torch.randn_like(x)

        xr = x.clone().requires_grad_(True)
        yr = mlp(xr)
        yr.backward(dy)
        ref_grads = [p.grad.clone() for p in mlp.parameters()]
        mlp.zero_grad()

        xn = x.clone().requires_grad_(True)
        yn = npu_swiglu_forward(mlp, xn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
        for p, g_ref in zip(mlp.parameters(), ref_grads, strict=True):
            torch.testing.assert_close(p.grad, g_ref, rtol=rtol, atol=atol)

    # Unsupported MLP layout (e.g. fc1/fc2) must raise clear AttributeError.
    class _UnsupportedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(32, 64)
            self.fc2 = nn.Linear(64, 32)

    with pytest.raises(AttributeError):
        npu_swiglu_forward(_UnsupportedMLP(), torch.randn(2, 32))


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
def test_npu_swiglu_matches_torch_reference():
    """Numerical parity: npu_swiglu(cat(gate, up)) ~= silu(gate(x)) * up(x), then down_proj."""
    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    class _Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(32, 64, bias=False)
            self.up_proj = nn.Linear(32, 64, bias=False)
            self.down_proj = nn.Linear(64, 32, bias=False)

    m = _Mlp().to("npu")
    x = torch.randn(2, 32, device="npu")
    ref = m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))
    torch.testing.assert_close(npu_swiglu_forward(m, x), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_swiglu_llama_phi3_glm4_parity(dtype):
    """Forward + backward parity against HF LlamaMLP (separate proj) and Phi3MLP / Glm4MLP (fused gate_up_proj)."""
    from transformers import Glm4Config, LlamaConfig, Phi3Config
    from transformers.models.glm4.modeling_glm4 import Glm4MLP
    from transformers.models.llama.modeling_llama import LlamaMLP
    from transformers.models.phi3.modeling_phi3 import Phi3MLP

    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    mlps = [
        LlamaMLP(LlamaConfig(hidden_size=64, intermediate_size=128)),
        Phi3MLP(Phi3Config(hidden_size=64, intermediate_size=128)),
        Glm4MLP(Glm4Config(hidden_size=64, intermediate_size=128)),
    ]
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (3e-2, 3e-2)
    for mlp in mlps:
        torch.manual_seed(0)
        mlp = mlp.to(device="npu", dtype=dtype)
        x = torch.randn(2, 8, 64, device="npu", dtype=dtype)
        dy = torch.randn_like(x)

        xr = x.clone().requires_grad_(True)
        yr = mlp(xr)
        yr.backward(dy)
        ref_grads = [p.grad.clone() for p in mlp.parameters()]
        mlp.zero_grad()

        xn = x.clone().requires_grad_(True)
        yn = npu_swiglu_forward(mlp, xn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
        for p, g_ref in zip(mlp.parameters(), ref_grads, strict=True):
            torch.testing.assert_close(p.grad, g_ref, rtol=rtol, atol=atol)

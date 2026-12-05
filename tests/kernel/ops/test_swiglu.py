import pytest
import torch
import torch.nn as nn

try:
    import torch_npu  # noqa: F401
    _NPU_OK = True
except ImportError:
    _NPU_OK = False


def test_swiglu_imports():
    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward
    assert callable(npu_swiglu_forward)


def test_swiglu_signature():
    import inspect

    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    params = list(inspect.signature(npu_swiglu_forward).parameters)
    assert params == ['self', 'hidden_state']


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_swiglu_matches_torch_reference():
    """Numerical parity: npu_swiglu(cat(gate, up)) ~= silu(gate(x)) * up(x), then down_proj."""
    import torch.nn.functional as F

    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    class _Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(32, 64, bias=False)
            self.up_proj = nn.Linear(32, 64, bias=False)
            self.down_proj = nn.Linear(64, 32, bias=False)

    m = _Mlp().to('npu')
    x = torch.randn(2, 32, device='npu')
    ref = m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))
    torch.testing.assert_close(npu_swiglu_forward(m, x), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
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
        mlp = mlp.to(device='npu', dtype=dtype)
        x = torch.randn(2, 8, 64, device='npu', dtype=dtype)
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
        for p, g_ref in zip(mlp.parameters(), ref_grads):
            torch.testing.assert_close(p.grad, g_ref, rtol=rtol, atol=atol)

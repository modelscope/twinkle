import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    _NPU_OK = True
except ImportError:
    _NPU_OK = False


def test_geglu_imports_and_signature():
    from twinkle.kernel.ops.geglu.npu import npu_geglu_forward

    assert callable(npu_geglu_forward)
    assert list(inspect.signature(npu_geglu_forward).parameters) == ['self', 'hidden_state']


def test_geglu_approximate_resolution():
    from twinkle.kernel.ops.geglu.npu import _resolve_geglu_approximate

    class _NoAct:
        pass

    class PytorchGELUTanh:
        pass

    class GELUActivation:
        pass

    class _Mod:
        def __init__(self, act):
            self.act_fn = act

    assert _resolve_geglu_approximate(_NoAct()) == 1
    assert _resolve_geglu_approximate(_Mod(PytorchGELUTanh())) == 1
    assert _resolve_geglu_approximate(_Mod(GELUActivation())) == 0
    assert _resolve_geglu_approximate(_Mod(nn.GELU(approximate='tanh'))) == 1
    assert _resolve_geglu_approximate(_Mod(nn.GELU(approximate='none'))) == 0
    assert _resolve_geglu_approximate(_Mod(nn.ReLU())) is None


def test_default_kernel_config_npu_expansion():
    from twinkle.kernel import DEFAULT_KERNEL_CONFIG
    from twinkle.kernel.config import _GEMMA_STYLE, _GLM4_ROPE_EXCLUDED_NPU, _LLAMA_STYLE
    from twinkle.kernel.registry import get_op

    assert {'npu', 'liger'}.issubset(get_op('geglu').implementations)

    for mod, rms, mlp in _GEMMA_STYLE:
        assert DEFAULT_KERNEL_CONFIG[f'{mod}.{rms}'].backends == ('npu', 'liger')
        assert DEFAULT_KERNEL_CONFIG[f'{mod}.{mlp}.forward'].backends == ('npu', 'liger')

    for mod, rms, mlp in _LLAMA_STYLE:
        assert DEFAULT_KERNEL_CONFIG[f'{mod}.{rms}'].backends == ('npu', 'liger')
        assert DEFAULT_KERNEL_CONFIG[f'{mod}.{mlp}.forward'].backends == ('npu', 'liger')
        expected_rope = ('liger', ) if mod in _GLM4_ROPE_EXCLUDED_NPU else ('npu', 'liger')
        assert DEFAULT_KERNEL_CONFIG[f'{mod}.apply_rotary_pos_emb'].backends == expected_rope

    q4 = 'transformers.models.qwen4_moe.modeling_qwen4_moe'
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.Qwen4MoeTextRMSNorm'].backends == ('npu', )
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.apply_rotary_pos_emb'].backends == ('npu', )
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.Qwen4MoeTextMLP.forward'].backends == ('npu', 'liger')
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.Qwen4MoeTextExperts.forward'].backends == ('npu', )
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.Qwen4MoeTextSparseMoeBlock.forward'].backends == ('npu', )
    assert DEFAULT_KERNEL_CONFIG[f'{q4}.Qwen4MoeTextRMSNormGated.forward'].backends == ('npu', )


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_geglu_matches_hf_gemma_mlps(dtype):
    """Forward + backward parity against real HF Gemma / Gemma2 / Gemma3 / Gemma4 MLPs."""
    from transformers import Gemma2Config, Gemma3TextConfig, Gemma4TextConfig, GemmaConfig
    from transformers.models.gemma.modeling_gemma import GemmaMLP
    from transformers.models.gemma2.modeling_gemma2 import Gemma2MLP
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

    from twinkle.kernel.ops.geglu.npu import npu_geglu_forward

    mlps = [
        GemmaMLP(GemmaConfig(hidden_size=64, intermediate_size=128)),
        Gemma2MLP(Gemma2Config(hidden_size=64, intermediate_size=128)),
        Gemma3MLP(Gemma3TextConfig(hidden_size=64, intermediate_size=128)),
        Gemma4TextMLP(
            Gemma4TextConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                layer_types=['full_attention', 'full_attention'],
            ),
            layer_idx=0,
        ),
    ]
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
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
        yn = npu_geglu_forward(mlp, xn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
        for p, g_ref in zip(mlp.parameters(), ref_grads):
            torch.testing.assert_close(p.grad, g_ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_geglu_exact_erf_and_unsupported_fallback():
    """Verify exact erf mode (approximate=0 vs CPU erf ground truth) and eager fallback."""
    from twinkle.kernel.ops.geglu.npu import npu_geglu_forward

    class _Mlp(nn.Module):
        def __init__(self, act_fn):
            super().__init__()
            self.gate_proj = nn.Linear(32, 64, bias=False)
            self.up_proj = nn.Linear(32, 64, bias=False)
            self.down_proj = nn.Linear(64, 32, bias=False)
            self.act_fn = act_fn

    torch.manual_seed(0)
    # Exact erf: compare against CPU fp32 erf (NPU eager F.gelu uses tanh approximation).
    m_erf = _Mlp(nn.GELU(approximate='none'))
    x_cpu = torch.randn(2, 32)
    ref_erf = m_erf.down_proj(F.gelu(m_erf.gate_proj(x_cpu), approximate='none') * m_erf.up_proj(x_cpu))
    m_erf_npu = m_erf.to('npu')
    x_npu = x_cpu.to('npu').requires_grad_(True)
    out_erf = npu_geglu_forward(m_erf_npu, x_npu)
    torch.testing.assert_close(out_erf.cpu(), ref_erf, rtol=1e-4, atol=1e-5)
    out_erf.sum().backward()
    assert x_npu.grad is not None

    # Unsupported activation falls back cleanly to eager act_fn(gate) * up.
    m_relu = _Mlp(nn.ReLU()).to('npu')
    x_r = torch.randn(2, 32, device='npu', requires_grad=True)
    ref_r = m_relu.down_proj(F.relu(m_relu.gate_proj(x_r)) * m_relu.up_proj(x_r))
    out_r = npu_geglu_forward(m_relu, x_r)
    torch.testing.assert_close(out_r, ref_r, rtol=1e-5, atol=1e-6)
    out_r.sum().backward()
    assert x_r.grad is not None

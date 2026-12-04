import pytest
import torch

try:
    import torch_npu  # noqa: F401
    _NPU_OK = True
except ImportError:
    _NPU_OK = False


def test_rotary_imports():
    from twinkle.kernel.ops.rotary.npu import (
        npu_apply_multimodal_rotary_pos_emb,
        npu_apply_rotary_pos_emb,
    )
    assert callable(npu_apply_rotary_pos_emb)
    assert callable(npu_apply_multimodal_rotary_pos_emb)


def test_rotary_signature_compat():
    """Signature must match HF apply_rotary_pos_emb so setattr swap is safe."""
    import inspect

    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

    sig = inspect.signature(npu_apply_rotary_pos_emb)
    params = list(sig.parameters)
    assert params[:4] == ['q', 'k', 'cos', 'sin']
    # position_ids and unsqueeze_dim must be optional
    assert sig.parameters['position_ids'].default is None
    assert sig.parameters['unsqueeze_dim'].default == 1


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_rotary_llama_partial_and_single_tensor_parity(dtype):
    """Forward + backward parity for Llama full RoPE, Phi3 partial RoPE, and Qwen4-MoE k=None single-tensor RoPE."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
    from transformers.models.llama.modeling_llama import rotate_half
    from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb as phi3_rope

    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.manual_seed(0)

    # 1. Llama full RoPE (B, H, S, D)
    q = torch.randn(2, 4, 8, 64, device='npu', dtype=dtype)
    k = torch.randn(2, 4, 8, 64, device='npu', dtype=dtype)
    cos = torch.randn(2, 8, 64, device='npu', dtype=dtype)
    sin = torch.randn(2, 8, 64, device='npu', dtype=dtype)
    dq, dk = torch.randn_like(q), torch.randn_like(k)

    qr, kr = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    qor, kor = llama_rope(qr, kr, cos, sin)
    (qor * dq + kor * dk).sum().backward()
    qn, kn = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    qon, kon = npu_apply_rotary_pos_emb(qn, kn, cos, sin)
    (qon * dq + kon * dk).sum().backward()
    torch.testing.assert_close(qon, qor, rtol=rtol, atol=atol)
    torch.testing.assert_close(kon, kor, rtol=rtol, atol=atol)
    torch.testing.assert_close(qn.grad, qr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(kn.grad, kr.grad, rtol=rtol, atol=atol)

    # 2. Phi3 partial RoPE (rotary_dim=32 < head_dim=64)
    cos_p, sin_p = cos[..., :32].contiguous(), sin[..., :32].contiguous()
    qr, kr = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    qor, kor = phi3_rope(qr, kr, cos_p, sin_p)
    (qor * dq + kor * dk).sum().backward()
    qn, kn = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    qon, kon = npu_apply_rotary_pos_emb(qn, kn, cos_p, sin_p)
    (qon * dq + kon * dk).sum().backward()
    torch.testing.assert_close(qon, qor, rtol=rtol, atol=atol)
    torch.testing.assert_close(kon, kor, rtol=rtol, atol=atol)
    torch.testing.assert_close(qn.grad, qr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(kn.grad, kr.grad, rtol=rtol, atol=atol)

    # 3. Qwen4-MoE single-tensor k=None call (B, S, H, D) with unsqueeze_dim=2 and partial RoPE
    qs = torch.randn(2, 8, 4, 64, device='npu', dtype=dtype)
    dqs = torch.randn_like(qs)
    qsr = qs.clone().requires_grad_(True)
    c2, s2 = cos_p.unsqueeze(2), sin_p.unsqueeze(2)
    qsr_rot = (qsr[..., :32] * c2) + (rotate_half(qsr[..., :32]) * s2)
    qsor = torch.cat([qsr_rot, qsr[..., 32:]], dim=-1)
    (qsor * dqs).sum().backward()

    qsn = qs.clone().requires_grad_(True)
    qson = npu_apply_rotary_pos_emb(qsn, cos=cos_p, sin=sin_p, unsqueeze_dim=2)
    assert isinstance(qson, torch.Tensor)
    (qson * dqs).sum().backward()
    torch.testing.assert_close(qson, qsor, rtol=rtol, atol=atol)
    torch.testing.assert_close(qsn.grad, qsr.grad, rtol=rtol, atol=atol)

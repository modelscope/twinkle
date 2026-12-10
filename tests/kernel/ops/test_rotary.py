import importlib.util
import inspect
import sys
import types

import pytest
import torch


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _install_fake_torch_npu(monkeypatch):
    """Install a CPU fake torch_npu.npu_rotary_mul enforcing CANN dtype and rotary-dim contracts."""
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if x.dtype != cos.dtype or x.dtype != sin.dtype:
            raise RuntimeError(f"npu_rotary_mul dtype mismatch: x={x.dtype}, cos={cos.dtype}, sin={sin.dtype}")
        if x.shape[-1] != cos.shape[-1] or x.shape[-1] != sin.shape[-1]:
            raise RuntimeError(
                f"npu_rotary_mul rotary_dim mismatch: x={x.shape[-1]}, cos={cos.shape[-1]}, sin={sin.shape[-1]}"
            )
        calls.append((tuple(x.shape), x.dtype))
        return (x * cos) + (_rotate_half(x) * sin)

    spec = importlib.util.spec_from_loader("torch_npu", loader=None)
    fake = types.ModuleType("torch_npu")
    fake.__spec__ = spec
    fake.npu_rotary_mul = _npu_rotary_mul
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    return calls


def test_rotary_imports():
    from twinkle.kernel.ops.rotary.npu import (
        npu_apply_multimodal_rotary_pos_emb,
        npu_apply_rotary_pos_emb,
    )

    assert callable(npu_apply_rotary_pos_emb)
    assert callable(npu_apply_multimodal_rotary_pos_emb)


def test_rotary_signature_compat():
    """Signature must match HF apply_rotary_pos_emb so setattr swap is safe."""
    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

    sig = inspect.signature(npu_apply_rotary_pos_emb)
    params = list(sig.parameters)
    assert params[:4] == ["q", "k", "cos", "sin"]
    # k, position_ids, and unsqueeze_dim must be optional (Qwen4-MoE calls with k=None)
    assert sig.parameters["k"].default is None
    assert sig.parameters["position_ids"].default is None
    assert sig.parameters["unsqueeze_dim"].default == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_rotary_full_partial_single_tensor_and_mixed_dtype_cpu(monkeypatch, dtype):
    """CPU forward+backward parity for full RoPE, partial RoPE, Qwen4 k=None, positional unsqueeze_dim & mixed dtype."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
    from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb as phi3_rope

    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

    calls = _install_fake_torch_npu(monkeypatch)
    rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.manual_seed(0)

    q = torch.randn(2, 4, 8, 64, dtype=dtype)
    k = torch.randn(2, 4, 8, 64, dtype=dtype)
    cos = torch.randn(2, 8, 64, dtype=dtype)
    sin = torch.randn(2, 8, 64, dtype=dtype)
    dq, dk = torch.randn_like(q), torch.randn_like(k)

    # 1. Full RoPE (Llama)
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

    # 2. Partial RoPE (Phi3 / Qwen3.5 / Qwen4-MoE: rotary_dim=32 < head_dim=64)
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
    # Verify pass-through half is untouched.
    torch.testing.assert_close(qon[..., 32:], q[..., 32:], rtol=0.0, atol=0.0)

    # 3. Qwen4-MoE single-tensor k=None call (B, S, H, D) with unsqueeze_dim=2 and partial RoPE
    qs = torch.randn(2, 8, 4, 64, dtype=dtype)
    dqs = torch.randn_like(qs)
    qsr = qs.clone().requires_grad_(True)
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb as qwen4_rope

        qsor = qwen4_rope(qsr, cos=cos_p, sin=sin_p, unsqueeze_dim=2)
    except ImportError:
        c2, s2 = cos_p.unsqueeze(2), sin_p.unsqueeze(2)
        qsor = torch.cat([(qsr[..., :32] * c2) + (_rotate_half(qsr[..., :32]) * s2), qsr[..., 32:]], dim=-1)
    (qsor * dqs).sum().backward()

    qsn = qs.clone().requires_grad_(True)
    qson = npu_apply_rotary_pos_emb(qsn, cos=cos_p, sin=sin_p, unsqueeze_dim=2)
    assert isinstance(qson, torch.Tensor)
    (qson * dqs).sum().backward()
    torch.testing.assert_close(qson, qsor, rtol=rtol, atol=atol)
    torch.testing.assert_close(qsn.grad, qsr.grad, rtol=rtol, atol=atol)

    # 4. Positional 5th arg as unsqueeze_dim=2 vs tensor position_ids
    q_bsnd = torch.randn(2, 8, 4, 64, dtype=dtype)
    k_bsnd = torch.randn(2, 8, 4, 64, dtype=dtype)
    q_pos, k_pos = npu_apply_rotary_pos_emb(q_bsnd, k_bsnd, cos, sin, 2)
    q_kw, k_kw = npu_apply_rotary_pos_emb(q_bsnd, k_bsnd, cos, sin, unsqueeze_dim=2)
    torch.testing.assert_close(q_pos, q_kw, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_pos, k_kw, rtol=0.0, atol=0.0)

    pos_ids = torch.arange(8).unsqueeze(0).expand(2, -1)
    q_pid, k_pid = npu_apply_rotary_pos_emb(q, k, cos, sin, position_ids=pos_ids)
    q_ref_pid, k_ref_pid = llama_rope(q, k, cos, sin)
    torch.testing.assert_close(q_pid, q_ref_pid, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_pid, k_ref_pid, rtol=rtol, atol=atol)

    # 5. Mixed dtype (bf16 q/k + fp32 cos/sin, as in Olmo2 / autocast) must cast cos/sin cleanly
    if dtype == torch.bfloat16:
        q_mix, k_mix = npu_apply_rotary_pos_emb(q, k, cos.float(), sin.float())
        assert q_mix.dtype == torch.bfloat16 and k_mix.dtype == torch.bfloat16
        assert len(calls) > 0


def test_npu_multimodal_rotary_cpu_forward_backward(monkeypatch):
    """Verify Qwen2.5-VL multimodal RoPE section splitting and backward on CPU."""
    from twinkle.kernel.ops.rotary.npu import npu_apply_multimodal_rotary_pos_emb

    _install_fake_torch_npu(monkeypatch)
    torch.manual_seed(3)
    q = torch.randn(2, 4, 8, 32, requires_grad=True)
    k = torch.randn(2, 4, 8, 32, requires_grad=True)
    cos = torch.randn(3, 2, 8, 32)
    sin = torch.randn(3, 2, 8, 32)
    qo, ko = npu_apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section=[4, 6, 6])
    assert qo.shape == q.shape and ko.shape == k.shape
    (qo.sum() + ko.sum()).backward()
    assert q.grad is not None and k.grad is not None


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_rotary_llama_partial_and_single_tensor_parity(dtype):
    """Forward + backward parity for Llama full RoPE, Phi3 partial RoPE, and Qwen4-MoE k=None single-tensor RoPE."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
    from transformers.models.llama.modeling_llama import rotate_half
    from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb as phi3_rope

    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.manual_seed(0)

    # 1. Llama full RoPE (B, H, S, D)
    q = torch.randn(2, 4, 8, 64, device="npu", dtype=dtype)
    k = torch.randn(2, 4, 8, 64, device="npu", dtype=dtype)
    cos = torch.randn(2, 8, 64, device="npu", dtype=dtype)
    sin = torch.randn(2, 8, 64, device="npu", dtype=dtype)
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
    qs = torch.randn(2, 8, 4, 64, device="npu", dtype=dtype)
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

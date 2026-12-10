import importlib.util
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


def _install_fake_torch_npu_moe(monkeypatch):
    """Install a differentiable CPU fake torch_npu for MoE permute / GMM / SwiGLU / unpermute."""

    def _npu_moe_token_permute(tokens: torch.Tensor, indices: torch.Tensor):
        num_tokens, top_k = indices.shape
        flat_experts = indices.reshape(-1)
        order = torch.argsort(flat_experts, stable=True)
        src_tokens = order // top_k
        permuted = tokens[src_tokens]
        row_ids_map = torch.empty_like(order)
        row_ids_map[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        return permuted, row_ids_map

    def _npu_moe_token_unpermute(permuted: torch.Tensor, row_ids_map: torch.Tensor, probs: torch.Tensor):
        num_tokens, top_k = probs.shape
        gathered = permuted[row_ids_map].view(num_tokens, top_k, -1)
        return (gathered * probs.unsqueeze(-1)).sum(dim=1)

    def _npu_grouped_matmul(
        x_list,
        w_list,
        bias=None,
        group_list=None,
        group_type: int = 0,
        split_item: int = 2,
        group_list_type: int = 1,
    ):
        assert group_list_type == 1, f"expected count-based group_list_type=1, got {group_list_type}"
        a, b = x_list[0], w_list[0]
        if a.dtype != b.dtype:
            raise RuntimeError(f"npu_grouped_matmul dtype mismatch: {a.dtype} vs {b.dtype}")
        counts = [int(c) for c in group_list.tolist()]
        offset = 0
        if group_type == 0:
            chunks = []
            for e, c in enumerate(counts):
                if c > 0:
                    chunks.append(a[offset : offset + c] @ b[e])
                    offset += c
            if not chunks:
                return [a.new_empty(0, b.shape[-1])]
            return [torch.cat(chunks, dim=0)]
        if group_type == 2:
            # a: (K_in, N_total), b: (N_total, N_out) -> (E, K_in, N_out)
            k_in, n_out = a.shape[0], b.shape[1]
            outs = []
            for c in counts:
                if c > 0:
                    outs.append(a[:, offset : offset + c] @ b[offset : offset + c, :])
                    offset += c
                else:
                    outs.append(a.new_zeros(k_in, n_out))
            return [torch.stack(outs, dim=0)]
        raise ValueError(f"Unsupported group_type={group_type}")

    def _npu_swiglu(x: torch.Tensor, dim: int = -1):
        gate, up = x.chunk(2, dim=dim)
        return F.silu(gate) * up

    spec = importlib.util.spec_from_loader("torch_npu", loader=None)
    fake = types.ModuleType("torch_npu")
    fake.__spec__ = spec
    fake.npu_moe_token_permute = _npu_moe_token_permute
    fake.npu_moe_token_unpermute = _npu_moe_token_unpermute
    fake.npu_grouped_matmul = _npu_grouped_matmul
    fake.npu_swiglu = _npu_swiglu
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    return fake


def _make_qwen4_moe_block_and_experts():
    """Construct real HF Qwen4MoeTextSparseMoeBlock (when available) or an exact contract mirror."""
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

        cfg = Qwen4MoeTextConfig(
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=24,
            shared_expert_intermediate_size=24,
            num_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            norm_topk_prob=True,
        )
        block = Qwen4MoeTextSparseMoeBlock(cfg)
    except ImportError:

        class _RefMLP(nn.Module):
            def __init__(self, h: int, inter: int):
                super().__init__()
                self.gate_proj = nn.Linear(h, inter, bias=False)
                self.up_proj = nn.Linear(h, inter, bias=False)
                self.down_proj = nn.Linear(inter, h, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _RefExperts(nn.Module):
            def __init__(self, num_experts: int, h: int, inter: int):
                super().__init__()
                self.num_experts = num_experts
                self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, h))
                self.down_proj = nn.Parameter(torch.empty(num_experts, h, inter))

            def forward(self, hidden_states, top_k_index, top_k_weights):
                final = torch.zeros_like(hidden_states)
                with torch.no_grad():
                    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for idx in hit:
                    e = idx[0]
                    if e == self.num_experts:
                        continue
                    pos, tok = torch.where(mask[e])
                    gate, up = F.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
                    cur = F.linear(F.silu(gate) * up, self.down_proj[e])
                    cur = cur * top_k_weights[tok, pos, None]
                    final.index_add_(0, tok, cur.to(final.dtype))
                return final

        class _RefRouter(nn.Module):
            def __init__(self, num_experts: int, h: int, top_k: int):
                super().__init__()
                self.top_k = top_k
                self.num_experts = num_experts
                self.hidden_dim = h
                self.weight = nn.Parameter(torch.empty(num_experts, h))

            def forward(self, hidden_states):
                flat = hidden_states.reshape(-1, self.hidden_dim)
                logits = F.linear(flat, self.weight)
                probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                scores, indices = torch.topk(probs, self.top_k, dim=-1)
                scores = (scores / scores.sum(dim=-1, keepdim=True)).to(logits.dtype)
                return logits, scores, indices

        class _RefSparseBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = _RefRouter(4, 32, 2)
                self.experts = _RefExperts(4, 32, 24)
                self.shared_expert = _RefMLP(32, 24)
                self.shared_expert_gate = nn.Linear(32, 1, bias=False)

            def forward(self, hidden_states):
                b, s, h = hidden_states.shape
                flat = hidden_states.view(-1, h)
                shared = self.shared_expert(flat)
                _, weights, indices = self.gate(flat)
                out = self.experts(flat, indices, weights)
                out = out + F.sigmoid(self.shared_expert_gate(flat)) * shared
                return out.reshape(b, s, h)

        block = _RefSparseBlock()

    with torch.no_grad():
        nn.init.normal_(block.experts.gate_up_proj, std=0.05)
        nn.init.normal_(block.experts.down_proj, std=0.05)
        nn.init.normal_(block.gate.weight, std=0.1)
    return block


def test_moe_imports():
    import torch

    from twinkle.kernel.ops.moe.npu import (
        GmmFunction,
        npu_grouped_mm,
        npu_packed_moe_experts_forward,
        npu_qwen3_5_moe_sparse_block_forward,
    )

    assert issubclass(GmmFunction, torch.autograd.Function)
    assert callable(npu_grouped_mm)
    assert callable(npu_packed_moe_experts_forward)
    assert callable(npu_qwen3_5_moe_sparse_block_forward)


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_npu_packed_moe_experts_forward_backward_and_arg_orders(monkeypatch, input_dtype):
    """CPU forward+backward parity for Qwen4/Qwen3.5 packed MoE experts, both arg orders, and weight caching."""
    from twinkle.kernel.ops.moe.npu import npu_packed_moe_experts_forward

    _install_fake_torch_npu_moe(monkeypatch)
    torch.manual_seed(0)

    block = _make_qwen4_moe_block_and_experts()
    experts = block.experts
    # Keep weights in fp32 even when input is bf16 to verify mixed-precision cast in _normalize_packed_expert_weights.
    x = torch.randn(10, 32, dtype=input_dtype)
    logits = torch.randn(10, 4)
    probs = F.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, 2, dim=-1)
    top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(input_dtype)
    dy = torch.randn_like(x)

    # Reference forward + backward (fp32 weights cast to input_dtype for parity with HF linear/bf16)
    ref_experts = _make_qwen4_moe_block_and_experts().experts
    with torch.no_grad():
        ref_experts.gate_up_proj.copy_(experts.gate_up_proj)
        ref_experts.down_proj.copy_(experts.down_proj)
    ref_experts = ref_experts.to(input_dtype)

    xr = x.clone().requires_grad_(True)
    wr = top_w.clone().requires_grad_(True)
    yr = ref_experts(xr, top_idx, wr)
    yr.backward(dy)

    # NPU path: order (hidden, top_k_index, top_k_weights)
    xn = x.clone().requires_grad_(True)
    wn = top_w.clone().requires_grad_(True)
    yn = npu_packed_moe_experts_forward(experts, xn, top_idx, wn)
    assert yn.dtype == input_dtype
    yn.backward(dy)

    rtol, atol = (1e-4, 1e-4) if input_dtype == torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(wn.grad, wr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        experts.gate_up_proj.grad.to(input_dtype), ref_experts.gate_up_proj.grad, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(experts.down_proj.grad.to(input_dtype), ref_experts.down_proj.grad, rtol=rtol, atol=atol)

    # Reversed arg order (hidden, top_k_weights, top_k_index) and full (T, E) routing weight gather
    with torch.no_grad():
        y_rev = npu_packed_moe_experts_forward(experts, x, top_w, top_idx)
        torch.testing.assert_close(y_rev, yn.detach(), rtol=0.0, atol=0.0)

        full_probs = torch.zeros(10, 4, dtype=input_dtype).scatter(-1, top_idx, top_w)
        y_full = npu_packed_moe_experts_forward(experts, x, top_idx, full_probs)
        torch.testing.assert_close(y_full, yn.detach(), rtol=0.0, atol=0.0)

    # Eval-mode weight cache hit and automatic invalidation on in-place weight mutation
    experts.requires_grad_(False)
    y_cached_1 = npu_packed_moe_experts_forward(experts, x, top_idx, top_w)
    assert hasattr(experts, "_npu_expert_cache")
    with torch.no_grad():
        experts.down_proj.mul_(2.0)
    y_cached_2 = npu_packed_moe_experts_forward(experts, x, top_idx, top_w)
    torch.testing.assert_close(y_cached_2, y_cached_1 * 2.0, rtol=rtol, atol=atol)


def test_npu_sparse_moe_block_qwen4_and_legacy_router_cpu(monkeypatch):
    """CPU forward+backward parity for Qwen4MoeTextSparseMoeBlock (3-tuple router + shared expert) and 4.x router."""
    from twinkle.kernel.ops.moe.npu import npu_packed_moe_experts_forward, npu_qwen3_5_moe_sparse_block_forward

    _install_fake_torch_npu_moe(monkeypatch)
    torch.manual_seed(7)

    block = _make_qwen4_moe_block_and_experts()
    x = torch.randn(2, 5, 32)
    dy = torch.randn_like(x)

    xr = x.clone().requires_grad_(True)
    yr = block(xr)
    yr.backward(dy)
    ref_grads = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()

    # Patch both experts.forward and block.forward (mirroring DEFAULT_KERNEL_CONFIG for Qwen4-MoE)
    monkeypatch.setattr(type(block.experts), "forward", npu_packed_moe_experts_forward)
    xn = x.clone().requires_grad_(True)
    yn = npu_qwen3_5_moe_sparse_block_forward(block, xn)
    yn.backward(dy)

    torch.testing.assert_close(yn, yr, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=1e-4, atol=1e-4)
    for p, g_ref in zip(block.parameters(), ref_grads, strict=True):
        torch.testing.assert_close(p.grad, g_ref, rtol=1e-4, atol=1e-4)

    # Transformers 4.x path: gate returns raw logits tensor (not 3-tuple), no shared expert
    class _LegacyBlock(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.top_k = 2
            self.norm_topk_prob = True
            self.gate = nn.Linear(32, 4, bias=False)
            self.experts = experts

    legacy = _LegacyBlock(block.experts)
    out_legacy = npu_qwen3_5_moe_sparse_block_forward(legacy, x)
    assert out_legacy.shape == x.shape


def test_qwen4_moe_default_config_and_kernelize_wiring(monkeypatch):
    """All 6 Qwen4-MoE targets are registered and install cleanly via kernelize when qwen4_moe is present."""
    from twinkle.kernel import DEFAULT_KERNEL_CONFIG, kernelize
    from twinkle.kernel import registry as reg
    from twinkle.kernel.ops.moe.npu import npu_packed_moe_experts_forward, npu_qwen3_5_moe_sparse_block_forward
    from twinkle.kernel.ops.rms_norm.npu import NpuRMSNormZeroCentered, npu_gated_rms_norm_forward
    from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb
    from twinkle.kernel.ops.swiglu.npu import npu_swiglu_forward

    q4 = "transformers.models.qwen4_moe.modeling_qwen4_moe"
    expected = {
        f"{q4}.Qwen4MoeTextRMSNorm": ("rms_norm", ("npu",)),
        f"{q4}.apply_rotary_pos_emb": ("rotary", ("npu",)),
        f"{q4}.Qwen4MoeTextMLP.forward": ("swiglu", ("npu", "liger")),
        f"{q4}.Qwen4MoeTextExperts.forward": ("moe_experts", ("npu",)),
        f"{q4}.Qwen4MoeTextSparseMoeBlock.forward": ("moe_block", ("npu",)),
        f"{q4}.Qwen4MoeTextRMSNormGated.forward": ("gated_rms_norm", ("npu",)),
    }
    for target, (op, backends) in expected.items():
        choice = DEFAULT_KERNEL_CONFIG[target]
        assert choice.op == op
        assert choice.backends == backends

    for op_name in ("rms_norm", "rotary", "swiglu", "moe_experts", "moe_block", "gated_rms_norm"):
        op_def = reg.get_op(op_name)
        orig_impl = op_def.implementations["npu"]
        monkeypatch.setitem(
            op_def.implementations,
            "npu",
            reg.KernelImpl(load=orig_impl.load, available=lambda: (True, None)),
        )

    # Verify kernelize resolves and installs all 6 targets (against real qwen4_moe when present,
    # or an exact-name stub module when running on older transformers).
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

        monkeypatch.setattr(q4_mod, "apply_rotary_pos_emb", q4_mod.apply_rotary_pos_emb)
        monkeypatch.setattr(q4_mod.Qwen4MoeTextMLP, "forward", q4_mod.Qwen4MoeTextMLP.forward)
        monkeypatch.setattr(q4_mod.Qwen4MoeTextExperts, "forward", q4_mod.Qwen4MoeTextExperts.forward)
        monkeypatch.setattr(q4_mod.Qwen4MoeTextSparseMoeBlock, "forward", q4_mod.Qwen4MoeTextSparseMoeBlock.forward)
        monkeypatch.setattr(q4_mod.Qwen4MoeTextRMSNormGated, "forward", q4_mod.Qwen4MoeTextRMSNormGated.forward)
        rms_inst = q4_mod.Qwen4MoeTextRMSNorm(32, group_size=16)
    except ImportError:
        pkg = types.ModuleType("transformers.models.qwen4_moe")
        pkg.__path__ = []
        q4_mod = types.ModuleType(q4)

        class Qwen4MoeTextRMSNorm(nn.Module):
            def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.group_size = group_size
                self.weight = nn.Parameter(torch.zeros(hidden_size))

        class Qwen4MoeTextMLP(nn.Module):
            def forward(self, x):
                return x

        class Qwen4MoeTextExperts(nn.Module):
            def forward(self, hidden_states, top_k_index, top_k_weights):
                return hidden_states

        class Qwen4MoeTextSparseMoeBlock(nn.Module):
            def forward(self, hidden_states):
                return hidden_states

        class Qwen4MoeTextRMSNormGated(nn.Module):
            def forward(self, hidden_states, gate):
                return hidden_states

        def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
            return q if k is None else (q, k)

        q4_mod.Qwen4MoeTextRMSNorm = Qwen4MoeTextRMSNorm
        q4_mod.Qwen4MoeTextMLP = Qwen4MoeTextMLP
        q4_mod.Qwen4MoeTextExperts = Qwen4MoeTextExperts
        q4_mod.Qwen4MoeTextSparseMoeBlock = Qwen4MoeTextSparseMoeBlock
        q4_mod.Qwen4MoeTextRMSNormGated = Qwen4MoeTextRMSNormGated
        q4_mod.apply_rotary_pos_emb = apply_rotary_pos_emb
        pkg.modeling_qwen4_moe = q4_mod
        monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe", pkg)
        monkeypatch.setitem(sys.modules, q4, q4_mod)
        rms_inst = Qwen4MoeTextRMSNorm(32, group_size=16)

    model = nn.Sequential(rms_inst)
    mapping = {k: DEFAULT_KERNEL_CONFIG[k] for k in expected}
    kernelize(model, mapping)

    assert type(model[0]) is NpuRMSNormZeroCentered
    assert q4_mod.apply_rotary_pos_emb is npu_apply_rotary_pos_emb
    assert q4_mod.Qwen4MoeTextMLP.forward is npu_swiglu_forward
    assert q4_mod.Qwen4MoeTextExperts.forward is npu_packed_moe_experts_forward
    assert q4_mod.Qwen4MoeTextSparseMoeBlock.forward is npu_qwen3_5_moe_sparse_block_forward
    assert q4_mod.Qwen4MoeTextRMSNormGated.forward is npu_gated_rms_norm_forward

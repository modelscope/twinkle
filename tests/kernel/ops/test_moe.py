import pytest
import torch
from torch import nn


def test_moe_imports():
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


class _PackedExperts(nn.Module):

    def __init__(self, gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
        super().__init__()
        self.gate_up_proj = nn.Parameter(gate_up_proj)
        self.down_proj = nn.Parameter(down_proj)


def test_normalize_packed_expert_weights_resolves_square_dsv4_gate_from_down_proj():
    from twinkle.kernel.ops.moe.npu import _normalize_packed_expert_weights

    # DeepSeek-V4 relation: hidden == 2 * intermediate. gate_up_proj is
    # therefore square even though it still uses F.linear [out, in] layout.
    experts, hidden, intermediate = 2, 8, 4
    gate_up = torch.arange(experts * hidden * hidden, dtype=torch.float32).reshape(experts, hidden, hidden)
    down = torch.arange(experts * hidden * intermediate,
                        dtype=torch.float32).reshape(experts, hidden, intermediate)
    module = _PackedExperts(gate_up, down)

    normalized_gate_up, normalized_down = _normalize_packed_expert_weights(module, torch.float32, hidden)

    assert torch.equal(normalized_gate_up, gate_up.transpose(1, 2))
    assert torch.equal(normalized_down, down.transpose(1, 2))


def test_normalize_packed_expert_weights_keeps_grouped_mm_layout():
    from twinkle.kernel.ops.moe.npu import _normalize_packed_expert_weights

    experts, hidden, intermediate = 2, 8, 4
    gate_up = torch.randn(experts, hidden, intermediate * 2)
    down = torch.randn(experts, intermediate, hidden)
    module = _PackedExperts(gate_up, down)

    normalized_gate_up, normalized_down = _normalize_packed_expert_weights(module, torch.float32, hidden)

    assert torch.equal(normalized_gate_up, gate_up)
    assert torch.equal(normalized_down, down)


def test_normalize_packed_expert_weights_rejects_inconsistent_layout():
    from twinkle.kernel.ops.moe.npu import _normalize_packed_expert_weights

    module = _PackedExperts(torch.randn(2, 7, 9), torch.randn(2, 5, 6))
    with pytest.raises(RuntimeError, match='Unable to determine packed expert weight layout'):
        _normalize_packed_expert_weights(module, torch.float32, hidden_dim=8)


def test_no_grad_npu_forward_switches_expert_weights_and_honors_custom_gate(monkeypatch):
    import sys
    from types import SimpleNamespace
    from torch.nn import functional as F
    from torch.nn.utils import parametrize
    from twinkle.kernel.ops.moe.npu import GmmFunction, npu_packed_moe_experts_forward

    class Offset(nn.Module):
        def forward(self, weight):
            return weight + self.offset

    experts = _PackedExperts(torch.arange(16.).reshape(1, 4, 4), torch.ones(1, 4, 2))
    experts.num_experts = 1

    def clipped_gate(gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate.clamp(max=1)) * up.clamp(-1, 1)

    experts._apply_gate = clipped_gate
    offset = Offset()
    offset.offset = 0
    parametrize.register_parametrization(experts, 'gate_up_proj', offset)
    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(
        npu_moe_token_permute=lambda x, ids: (x, ids),
        npu_moe_token_unpermute=lambda x, ids, probs: x * probs))
    monkeypatch.setattr(GmmFunction, 'apply', lambda x, counts, weight: x @ weight[0])
    x = torch.tensor([[1., 0., 0., 0.]])
    outputs = []
    with torch.no_grad():
        for tenant_offset in (0, -10):
            offset.offset = tenant_offset
            out = npu_packed_moe_experts_forward(experts, x, torch.tensor([[0]]), torch.ones(1, 1))
            expected = F.linear(clipped_gate(F.linear(x, experts.gate_up_proj[0])), experts.down_proj[0])
            torch.testing.assert_close(out, expected)
            outputs.append(out)
    assert not torch.equal(*outputs)

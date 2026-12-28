# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from twinkle.kernel.ops.moe.npu import _normalize_packed_expert_weights


@pytest.mark.parametrize('intermediate', [4, 6, 8])
@pytest.mark.parametrize('input_major', [False, True])
def test_paired_layout(intermediate, input_major):
    gate = torch.arange(2 * 8 * 2 * intermediate).reshape(2, 2 * intermediate, 8).float()
    down = torch.arange(2 * 8 * intermediate).reshape(2, 8, intermediate).float()
    expected = gate.transpose(1, 2), down.transpose(1, 2)
    first, second = expected if input_major else (gate, down)
    module = SimpleNamespace(gate_up_proj=first.contiguous(), down_proj=second.contiguous())
    actual = _normalize_packed_expert_weights(module, torch.float32, 8)
    torch.testing.assert_close(actual, expected)

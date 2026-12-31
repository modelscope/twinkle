# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.transformers.moe.ep_utils import token_pre_all2all, tokens_post_all2all

# The single-rank collective is an identity in both directions.
_GROUP = SimpleNamespace(size=lambda: 1)


@pytest.mark.parametrize('routes', [[[3], [0], [1]], [[3, 1, 0], [1, 1, 0], [0, 3, 1]]])
def test_ep_combine_routing_and_gradients(routes):
    # Empty expert 2 and repeated assignments must not change the slot-to-weight pairing.
    selected = torch.tensor(routes)
    mask = torch.nn.functional.one_hot(selected, num_classes=4).permute(2, 1, 0)
    counts = mask.sum((1, 2)).unsqueeze(0)
    splits = [selected.numel()]
    x = torch.arange(1., 7.).view(3, 2).requires_grad_()
    weights = torch.arange(1., selected.numel() + 1).view_as(selected).requires_grad_()
    scales = torch.tensor([2., -1., 3., 4.])

    tokens, mapping, scores, shape = token_pre_all2all(x, mask, weights, 4, splits, splits, counts, _GROUP)
    experts = tokens * scales.repeat_interleave(counts[0]).unsqueeze(1)
    actual = tokens_post_all2all(experts, scores, 4, splits, splits, counts, mapping, shape, _GROUP)
    expected = x * (weights * scales[selected]).sum(dim=1, keepdim=True)
    dy = torch.tensor([[1., 2.], [-3., 4.], [5., -6.]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weights), dy),
        torch.autograd.grad(expected, (x, weights), dy), rtol=0, atol=0)


def _combine(outputs, weights):
    # One expert per slot, with every expert receiving the same tokens in token order.
    k, n, hidden = outputs.shape
    mapping = torch.arange(n, device=outputs.device).repeat(k)
    counts = torch.full((1, k), n)
    splits = [n * k]
    return tokens_post_all2all(outputs.reshape(n * k, hidden), weights.flatten(), k, splits, splits, counts,
                               mapping, torch.Size((n, hidden)), _GROUP)


def test_ep_combine_empty_tokens_keeps_backward():
    outputs = torch.empty(3, 0, 5, requires_grad=True)
    weights = torch.empty(3, 0, requires_grad=True)
    result = _combine(outputs, weights)
    assert result.shape == (0, 5)
    result.sum().backward()
    assert outputs.grad.shape == outputs.shape
    assert weights.grad.shape == weights.shape


@pytest.mark.parametrize('dtype,small', [(torch.float16, 1.), (torch.bfloat16, 1.), (torch.float64, 2.**-38)])
def test_ep_combine_accumulation_precision(dtype, small):
    outputs = torch.tensor([4096., small, -4096.], dtype=dtype).view(3, 1, 1)
    result = _combine(outputs, torch.ones(3, 1, dtype=dtype))
    torch.testing.assert_close(result, torch.full_like(outputs[0], small), rtol=0, atol=0)


@pytest.mark.accel(1)
def test_ep_combine_repeated_low_precision_assignments():
    # Each small contribution is lost if added individually to a BF16 accumulator.
    device = torch.accelerator.current_accelerator()
    outputs = torch.ones(8, 1024, 128, dtype=torch.bfloat16, device=device)
    outputs[0] = 512.
    weights = torch.full((8, 1024), 0.125, dtype=outputs.dtype, device=device)
    expected = (outputs.float().sum(0) / 8).to(outputs.dtype)
    for _ in range(3):
        torch.testing.assert_close(_combine(outputs, weights), expected, rtol=0, atol=0)

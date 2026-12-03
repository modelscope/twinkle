# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn.functional as F

from twinkle.loss import ChunkedLinearCrossEntropyLoss, torch_loss_mapping


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("skip", [True, False])
@pytest.mark.parametrize("fused", [True, False])
def test_loss_and_gradients_match_dense_ce(reduction, skip, fused):
    rng = torch.Generator().manual_seed(12)
    hidden = torch.randn(2, 5, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    head = torch.nn.Linear(4, 13, bias=True, dtype=hidden.dtype)
    labels = torch.tensor([[1, 2, 99, -100, 3], [4, 0, 1, 99, 2]])
    scale = torch.rand(labels.shape, generator=rng, dtype=hidden.dtype)
    scale[0, 0] = 0
    valid = (labels != -100) & (labels != 99)
    logits = head(hidden)
    params = (hidden, head.weight, head.bias)
    cap, smoothing = 1.8, 0.2
    expected = F.cross_entropy(
        cap * (logits[valid] / cap).tanh(), labels[valid], reduction="none", label_smoothing=smoothing
    ) * scale[valid]
    expected = expected.sum() if reduction == "sum" else expected.mean()
    expected_grads = torch.autograd.grad(expected * 0.6, params, retain_graph=not fused)

    loss = ChunkedLinearCrossEntropyLoss(
        chunk_size=3, ignore_index=99, reduction=reduction, label_smoothing=smoothing,
        softcap=cap, skip_ignored_tokens=skip,
    )
    outputs = {"logits": hidden, "lm_head": head} if fused else {"logits": logits}
    result = loss({"labels": labels, "loss_scale": scale}, outputs)
    torch.testing.assert_close(result["loss"], expected)
    assert result["num_tokens"] == (valid.sum() if reduction == "sum" else 0)
    for actual, reference in zip(torch.autograd.grad(result["loss"] * 0.6, params), expected_grads):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("skip", [True, False])
def test_all_ignored_produces_zero_grads(reduction, skip):
    hidden = torch.randn(2, 3, requires_grad=True)
    head = torch.nn.Linear(3, 5)
    result = ChunkedLinearCrossEntropyLoss(chunk_size=1, reduction=reduction, skip_ignored_tokens=skip)(
        {"labels": torch.full((2,), -100)}, {"logits": hidden, "lm_head": head}
    )
    assert result["loss"].item() == 0
    assert result["num_tokens"] == (1 if reduction == "sum" else 0)
    for grad in torch.autograd.grad(result["loss"], (hidden, head.weight, head.bias)):
        assert torch.count_nonzero(grad) == 0


def test_bf16_frozen_head_and_chunk_bound(monkeypatch):
    hidden = torch.randn(9, 4, generator=torch.Generator().manual_seed(24), requires_grad=True)
    head = torch.nn.Linear(4, 13, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    labels = torch.tensor([0, 1, 2, -100, 4, 5, 6, -100, 8])
    expected = F.cross_entropy(head(hidden.bfloat16()).float(), labels, reduction="sum")
    (dh,) = torch.autograd.grad(expected, (hidden,))
    calls = []
    linear = F.linear

    def record(input, weight, bias=None):
        calls.append(input.shape[0])
        return linear(input, weight, bias)

    monkeypatch.setattr(F, "linear", record)
    result = ChunkedLinearCrossEntropyLoss(chunk_size=3)({"labels": labels}, {"logits": hidden, "lm_head": head})
    result["loss"].backward()
    assert calls == [3, 3, 1, 3, 3, 1]
    assert head.weight.grad is None
    torch.testing.assert_close(result["loss"], expected)
    torch.testing.assert_close(hidden.grad, dh, atol=0.004, rtol=0.02)


def test_registry_and_micro_batch_denominators():
    assert torch_loss_mapping["chunked_linear_cross_entropy"] is ChunkedLinearCrossEntropyLoss
    rows = [[{"labels": [-100, 1]}, {"labels": [99, 2]}], [{"labels": [1]}]]
    assert ChunkedLinearCrossEntropyLoss(ignore_index=99).batch_normalizer(rows) == 3
    assert ChunkedLinearCrossEntropyLoss(ignore_index=99, reduction="mean").micro_batch_scale(
        rows, [0]
    ) == pytest.approx(2 / 3)

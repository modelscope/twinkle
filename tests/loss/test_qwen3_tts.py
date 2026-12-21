# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn.functional as F

from twinkle.loss import Qwen3TTSLoss


def test_residual_heads_and_gradients():
    logits = torch.randn(3, 15, 7, requires_grad=True)
    labels = torch.arange(45).view(3, 15) % 7
    main = torch.tensor(1.2, requires_grad=True)
    terms = dict(sub_talker_logits=logits, sub_talker_labels=labels, talker_loss=main)
    expected = torch.stack([F.cross_entropy(logits[:, i], labels[:, i]) for i in range(15)])
    total = Qwen3TTSLoss()([], terms)['loss']
    torch.testing.assert_close(total, main + 0.3 * expected.mean())
    total.backward()
    assert main.grad == 1
    assert logits.grad.abs().sum((0, 2)).gt(0).all()


def test_remainder_and_shape_guard():
    loss = Qwen3TTSLoss()
    assert loss.micro_batch_scale([1, 2], [0]) == 0.5
    assert loss.micro_batch_scale([1], [0]) == 1
    with pytest.raises(ValueError, match='one utterance'):
        loss.micro_batch_scale([1, 2], [0, 1])
    with pytest.raises(ValueError, match='align'):
        loss([], dict(sub_talker_logits=torch.randn(2, 14, 10), sub_talker_labels=torch.zeros(2, 14)))

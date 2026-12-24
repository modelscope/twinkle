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
    # A single utterance needs no row mask: averaging its frames is its per-utterance mean.
    inputs = dict(codec_mask=torch.ones(1, 3, dtype=torch.bool))
    total = Qwen3TTSLoss()(inputs, terms)['loss']
    torch.testing.assert_close(total, main + 0.3 * expected.mean())
    total.backward()
    assert main.grad == 1
    assert logits.grad.abs().sum((0, 2)).gt(0).all()


def test_codec_mask_is_required():
    terms = dict(
        sub_talker_logits=torch.randn(4, 15, 7),
        sub_talker_labels=torch.zeros(4, 15, dtype=torch.long),
        talker_loss=torch.tensor(1.0),
        logits=torch.randn(2, 3, 7))
    # Without the row mask the residual term is averaged over all frames at once, which weights the
    # utterances by length instead of equally; the loss must refuse rather than compute it.
    for inputs in ({}, []):
        with pytest.raises(ValueError, match='codec_mask is required'):
            Qwen3TTSLoss()(inputs, terms)


def test_codebook_count_and_shape_guard():
    with pytest.raises(ValueError, match='positive'):
        Qwen3TTSLoss(num_residual_codebooks=0)
    loss = Qwen3TTSLoss()
    with pytest.raises(ValueError, match='align'):
        loss([], dict(sub_talker_logits=torch.randn(2, 14, 10), sub_talker_labels=torch.zeros(2, 14)))
    with pytest.raises(ValueError, match='nonempty'):
        loss.micro_batch_scale([], [])


def test_unequal_utterances_and_short_last_micro_batch():
    # The Talker predicts the audio frames plus EOS. Residual heads predict only audio.
    loss = Qwen3TTSLoss(num_residual_codebooks=2)
    sizes = [1, 3, 2]
    main = torch.randn(3, 5, 7, requires_grad=True)
    sub = torch.randn(3, 5, 2, 7, requires_grad=True)
    mask = torch.arange(5)[None, :] < torch.tensor(sizes)[:, None]
    labels = torch.randint(7, (3, 5))
    labels[torch.arange(5)[None, :] > torch.tensor(sizes)[:, None]] = -100
    targets = torch.randint(7, (3, 5, 2))
    expected = []
    for i, n in enumerate(sizes):
        talker = F.cross_entropy(main[i, :n + 1], labels[i, :n + 1])
        residual = F.cross_entropy(sub[i, :n].flatten(0, 1), targets[i, :n].flatten())
        expected.append(talker + 0.3 * residual)
    reference = torch.stack(expected).mean()
    gradients = torch.autograd.grad(reference, (main, sub))
    for plan in ([[0, 1, 2]], [[1, 0], [2]], [[0], [1], [2]]):
        total = 0
        for ids in plan:
            inputs = dict(codec_mask=mask[ids], codec_0_labels=F.pad(labels[ids, :-1], (1, 0), value=-100))
            outputs = dict(
                logits=main[ids],
                talker_loss=F.cross_entropy(main[ids].flatten(0, 1), labels[ids].flatten()),
                sub_talker_logits=sub[ids][mask[ids]],
                sub_talker_labels=targets[ids][mask[ids]])
            total += loss.micro_batch_scale(sizes, ids) * loss(inputs, outputs)['loss']
        torch.testing.assert_close(total, reference)
        torch.testing.assert_close(torch.autograd.grad(total, (main, sub)), gradients)


def test_inconsistent_frame_boundaries():
    terms = dict(sub_talker_logits=torch.randn(2, 15, 7), sub_talker_labels=torch.zeros(2, 15, dtype=torch.long))
    for mask in ([[0, 1], [0, 0]], [[1, 1], [0, 0]], [[1, 1], [0, 1]]):
        inputs = dict(
            codec_mask=torch.tensor(mask, dtype=torch.bool), codec_0_labels=torch.ones(2, 2, dtype=torch.long))
        with pytest.raises(ValueError, match='matching residual frames'):
            Qwen3TTSLoss()(inputs, terms)

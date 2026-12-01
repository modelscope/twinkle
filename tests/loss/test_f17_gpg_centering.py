# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row P08: GPG score_centering numerics, hand-computed (oracle independent of the product).

Kills: P08 -- the centering correction could silently stop biting. Reverse: zero the correction
term and the hand-computed loss equality goes red.
Oracle: the published formula (residual = p_sampler - tail_ratio * p_train, centering =
sum(residual * logp_train)) evaluated with plain Python math on a 2-token, vocab-3 batch.
"""
import math

import pytest
import torch

from twinkle.loss import GPGLoss


def _hand_case():
    logits = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [9.0, 9.0, 9.0]]])
    labels = torch.tensor([[1, 1, -100]])
    advantages = [[1.0, 2.0]]
    ids, sampler_logps, expected_tokens = [], [], []
    for pos, adv in ((0, 1.0), (1, 2.0)):
        row = [2.0, 0.0, 0.0] if pos == 0 else [0.0, 2.0, 0.0]
        z = logsumexp(row)
        logps = [v - z for v in row]
        top2 = sorted(range(3), key=lambda i: -row[i])[:2]
        head = [logps[i] for i in top2]
        drifted = [v - 0.5 for v in head]
        ids.append(top2)
        sampler_logps.append(drifted)
        # hand-evaluated correction for this position
        train_probs = [math.exp(v) for v in head]
        sampler_probs = [math.exp(v) for v in drifted]
        train_mass = sum(train_probs)
        sampler_mass = sum(sampler_probs)
        tail_ratio = max(1 - sampler_mass, 1e-6) / max(1 - train_mass, 1e-6)
        centering = sum((sp - tail_ratio * tp) * lp
                        for sp, tp, lp in zip(sampler_probs, train_probs, head))
        sampled_logp = logps[1]  # the label token is 1 at both positions
        expected_tokens.append(-sampled_logp * adv + adv * centering)
    expected_loss = sum(expected_tokens) / len(expected_tokens)
    return logits, labels, advantages, ids, sampler_logps, expected_loss


def logsumexp(row):
    m = max(row)
    return m + math.log(sum(math.exp(v - m) for v in row))


def test_gpg_score_centering_matches_the_hand_computed_correction():
    logits, labels, advantages, ids, sampler_logps, expected_loss = _hand_case()
    loss_fn = GPGLoss(loss_type='gpg', score_centering=True, score_centering_top_k=2)
    result = loss_fn({'labels': labels}, {'logits': logits}, advantages=advantages,
                     rollout_topk_ids=[ids], rollout_topk_logps=[sampler_logps])
    assert result['loss'].item() == pytest.approx(expected_loss, abs=1e-5)
    plain = GPGLoss(loss_type='gpg')({'labels': labels}, {'logits': logits}, advantages=advantages)['loss']
    assert abs(result['loss'].item() - plain.item()) > 1e-6  # the correction must bite


def test_centering_channel_reports_sum_and_token_count():
    logits, labels, advantages, ids, sampler_logps, _ = _hand_case()
    loss_fn = GPGLoss(loss_type='gpg', score_centering=True, score_centering_top_k=2)
    result = loss_fn({'labels': labels}, {'logits': logits}, advantages=advantages,
                     rollout_topk_ids=[ids], rollout_topk_logps=[sampler_logps])
    channel = result['channel_loss']['score_centering']
    assert channel[1].item() == 2.0  # two trainable tokens
    assert math.isfinite(channel[0].item())


def test_centering_requires_gpg_and_a_top_k():
    with pytest.raises(ValueError, match='gpg'):
        GPGLoss(score_centering=True, score_centering_top_k=2)
    with pytest.raises(ValueError, match='score_centering_top_k'):
        GPGLoss(loss_type='gpg', score_centering=True)


def test_centering_without_rollout_heads_fails_loudly():
    logits, labels, advantages, _, _, _ = _hand_case()
    loss_fn = GPGLoss(loss_type='gpg', score_centering=True, score_centering_top_k=2)
    with pytest.raises(ValueError, match='rollout_topk'):
        loss_fn({'labels': labels}, {'logits': logits}, advantages=advantages)

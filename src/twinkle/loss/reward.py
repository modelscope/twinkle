# Copyright (c) ModelScope Contributors. All rights reserved.
"""Pairwise Bradley-Terry reward-model loss; the batch must be interleaved ``[chosen_1, rejected_1, chosen_2,
rejected_2, ...]`` and the loss reads one scalar score per sequence from ``outputs['logits']``.
"""
from typing import TYPE_CHECKING

from twinkle.data_format import LossOutput
from twinkle.loss.base import Loss

if TYPE_CHECKING:
    import torch


class RewardLoss(Loss):
    """Pairwise Bradley-Terry reward-model loss over interleaved chosen/rejected scores.

    Args:
        center_rewards_coefficient: If > 0, add ``coef * mean((r_chosen + r_rejected) ** 2)`` to
            keep reward magnitudes centred near zero (rewards are identified only up to an
            additive constant). None/0 disables it.
    """

    # Reads outputs['logits'] (the [B, 1] score head), not per-token logps.
    require_logits = True
    require_logps = False
    sample_mean_micro_batches = True

    def __init__(self, center_rewards_coefficient: float = 0.0, **kwargs):
        super().__init__()
        self.center_rewards_coefficient = center_rewards_coefficient or 0.0

    def micro_batch_scale(self, inputs, indices, *, batch_size=None):
        return self.sample_mean_micro_batch_scale(inputs, indices, batch_size=batch_size)

    def __call__(self, inputs, outputs, **kwargs) -> LossOutput:
        import torch  # noqa: F811 - runtime import; the module-level one is TYPE_CHECKING only
        import torch.nn.functional as F

        logits = outputs['logits']
        # The head emits [B, 1]; flatten to [B] so the interleaved split is unambiguous. The scores
        # are one value per sample, so the objective runs in fp32 even under a bf16 head.
        scores = logits.reshape(-1).float()
        assert scores.numel() % 2 == 0, (
            f'RewardLoss needs an even batch (interleaved chosen/rejected pairs), got {scores.numel()} scores.')
        chosen = scores[0::2]
        rejected = scores[1::2]

        loss = -F.logsigmoid(chosen - rejected).mean()
        if self.center_rewards_coefficient > 0:
            loss = loss + self.center_rewards_coefficient * torch.mean((chosen + rejected)**2)
        return LossOutput(loss=loss, num_tokens=0)

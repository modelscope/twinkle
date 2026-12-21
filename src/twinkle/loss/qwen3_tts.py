# Copyright (c) ModelScope Contributors. All rights reserved.
import torch.nn.functional as F

from twinkle.data_format import LossOutput
from .base import Loss


class Qwen3TTSLoss(Loss):
    """Talker time loss plus aligned residual-codebook CE, averaged within each micro-batch."""

    require_logps = False
    reduction = 'mean'

    def __init__(self, sub_talker_loss_weight: float = 0.3):
        self.sub_talker_loss_weight = sub_talker_loss_weight

    def micro_batch_scale(self, inputs, indices):
        # Weight the two means together by sample count, including a short last group.
        if not inputs or len(indices) != 1:
            raise ValueError('Qwen3-TTS needs one utterance per micro-batch for equal weighting')
        return 1.0 / len(inputs)

    def __call__(self, inputs, outputs, **kwargs):
        logits = outputs['sub_talker_logits']
        targets = outputs['sub_talker_labels']
        if targets.ndim != 2 or not targets.numel() or targets.size(1) != 15 or logits.shape[:-1] != targets.shape:
            raise ValueError('Residual logits must align with nonempty codebook targets')
        # Head i already predicts codebook i+1. A second causal shift loses the final head.
        residual = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        total = outputs['talker_loss'] + self.sub_talker_loss_weight * residual
        return LossOutput(loss=total, num_tokens=0)

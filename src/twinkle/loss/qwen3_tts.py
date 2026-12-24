# Copyright (c) ModelScope Contributors. All rights reserved.
import torch.nn.functional as F

from twinkle.data_format import LossOutput
from .base import Loss


class Qwen3TTSLoss(Loss):
    """Average the Talker and aligned residual losses per utterance, then across utterances.

    For multi-utterance batches the model's scalar Talker mean has lost the row boundaries.
    Retain its logits and use the collator's codec labels and row-major frame mask instead.
    ``codec_mask`` is required: it carries the row boundaries the per-utterance mean depends on.
    """

    require_logps = False
    require_logits = True
    reduction = 'mean'

    def __init__(self, sub_talker_loss_weight: float = 0.3, num_residual_codebooks: int = 15):
        if (not isinstance(num_residual_codebooks, int) or isinstance(num_residual_codebooks, bool)
                or num_residual_codebooks < 1):
            raise ValueError('num_residual_codebooks must be a positive integer')
        self.num_residual_codebooks = num_residual_codebooks
        self.sub_talker_loss_weight = sub_talker_loss_weight

    def micro_batch_scale(self, inputs, indices):
        if not inputs or not indices:
            raise ValueError('Qwen3-TTS requires a nonempty batch and micro-batch')
        return len(indices) / len(inputs)

    def __call__(self, inputs, outputs, **kwargs):
        logits = outputs['sub_talker_logits']
        targets = outputs['sub_talker_labels']
        if (targets.ndim != 2 or not targets.numel() or targets.size(1) != self.num_residual_codebooks
                or logits.shape[:-1] != targets.shape):
            raise ValueError('Residual logits must align with nonempty codebook targets')

        # Head i predicts codebook i+1 at the same frame. Only the Talker needs a time shift.
        frame_loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction='none')
        frame_loss = frame_loss.view_as(targets).mean(dim=1)
        mask = inputs.get('codec_mask') if isinstance(inputs, dict) else None
        if mask is None:
            # Without the row mask the residual term can only be averaged over every frame at once,
            # which weights the utterances by length instead of equally. Refuse rather than compute it.
            raise ValueError('codec_mask is required: it marks the real audio frames of every utterance; '
                             'without it the residual term is averaged over all frames at once')
        if mask.size(0) == 1:
            main = outputs['talker_loss']
            residual = frame_loss.mean()
        else:
            # The Talker supervises EOS as well. Count its non-padding labels separately.
            labels = inputs['codec_0_labels'][:, 1:]
            lengths = mask.sum(1, keepdim=True)
            counts = labels.ne(-100).sum(1)
            frame_counts = lengths.expand_as(mask)[mask]
            if frame_counts.shape != frame_loss.shape or ((lengths[:, 0] == 0) | (counts == 0)).any():
                raise ValueError('Each utterance needs Talker labels and matching residual frames')
            scores = outputs['logits'][:, :-1].flatten(0, 1).float()
            token_loss = F.cross_entropy(scores, labels.flatten(), reduction='none')
            main = (token_loss.view_as(labels).sum(1) / counts).mean()
            residual = (frame_loss / frame_counts).sum() / mask.size(0)

        total = main + self.sub_talker_loss_weight * residual
        return LossOutput(loss=total, num_tokens=0)

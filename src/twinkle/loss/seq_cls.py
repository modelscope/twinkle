# Copyright (c) ModelScope Contributors. All rights reserved.
"""Sequence-classification loss; ``problem_type`` is REQUIRED and inputs/outputs are per-sample (one row per sequence),
returning ``num_tokens=0``.
"""
from torch import nn

from twinkle.data_format import LossOutput
from .base import Loss

PROBLEM_TYPES = ('regression', 'single_label_classification', 'multi_label_classification')


class SeqClsLoss(Loss):
    """Sequence classification loss dispatching MSE/CE/BCE by ``problem_type``.

    ``inputs['labels']``: ``[B]`` (regression / single-label) or ``[B, num_labels]`` (multi-label
    one-hot); ``outputs['logits']``: ``[B, num_labels]``, already reduced to one row per sequence.
    """

    require_logits = True
    require_entropy = False
    require_logps = False
    sample_mean_micro_batches = True

    def __init__(self, problem_type: str, num_labels: int, **kwargs):
        super().__init__()
        if problem_type not in PROBLEM_TYPES:
            raise ValueError(f'problem_type must be one of {PROBLEM_TYPES}, got {problem_type!r}. '
                             'It is required (not inferred) so the objective is explicit.')
        self.problem_type = problem_type
        self.num_labels = num_labels

    def micro_batch_scale(self, inputs, indices, *, batch_size=None):
        return self.sample_mean_micro_batch_scale(inputs, indices, batch_size=batch_size)

    def __call__(self, inputs, outputs, **kwargs) -> LossOutput:
        logits = outputs['logits']
        labels = inputs['labels'].to(logits.device)

        if self.problem_type == 'regression':
            loss_fct = nn.MSELoss()
            # MSE demands matching dtypes (a bf16 head vs float32 targets raises); HF's
            # *ForSequenceClassification casts the same way, and multi_label below already does.
            labels = labels.to(logits.dtype)
            # num_labels==1: squeeze the trailing class axis so [B,1] vs [B] broadcast cleanly, matching
            # legacy (transformers_seq_cls_forward / seq_cls_loss_func).
            if self.num_labels == 1:
                loss = loss_fct(logits.squeeze(), labels.squeeze())
            else:
                loss = loss_fct(logits, labels)
        elif self.problem_type == 'single_label_classification':
            loss_fct = nn.CrossEntropyLoss()
            # The objective runs in fp32: a bf16 softmax rounds a trailing class's loss and gradient
            # to 0. The cast is cheap here since the logits are [N, num_labels].
            loss = loss_fct(logits.view(-1, self.num_labels).float(), labels.view(-1))
        else:  # multi_label_classification
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits.float(), labels.float())

        return LossOutput(loss=loss, num_tokens=0)

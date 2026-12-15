# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from twinkle.data_format import LossOutput
from twinkle.loss.grpo import GRPOLoss

if TYPE_CHECKING:
    import torch


class OPSDLoss(GRPOLoss):
    """On-Policy Self-Distillation (OPSD) loss.

    One model acts as both teacher (privileged context: question + rubric) and student
    (query-only prompt), scored on the STUDENT's own on-policy rollout, so per-token alignment
    is exact. Per-token k3 surrogate (teacher detached):
    ``r = teacher_logp - student_logp; loss = exp(r) - r - 1``, aggregated BNPO-style token-mean.

    Notes:
        * ``teacher_logps`` comes via a dedicated kwarg, falling back to ``ref_logps``. Provide it
          in RESPONSE-ONLY form (one log-prob per trainable token): teacher and student prompts
          differ in length, so the full-sequence (right-padded) form must NOT be used here.
        * ``reverse=True`` (r = teacher - student) pulls teacher-preferred tokens up; this k3
          surrogate shares only the gradient direction with the paper's full-vocab JSD / PG forms
          and is deliberately logits-free.
    """

    require_logps = True
    require_logits = False

    def __init__(
        self,
        beta: float = 0.0,
        ignore_index: int = -100,
        reverse: bool = True,
        **kwargs,
    ):
        # epsilon is unused (no PPO ratio here) but kept in the ctor so the shared
        # ``set_loss(epsilon=..., beta=...)`` call site does not need special-casing.
        super().__init__(epsilon=kwargs.pop('epsilon', 0.2), beta=beta, ignore_index=ignore_index, **kwargs)
        self.reverse = reverse

    def _aggregate_loss(self, per_token_loss, loss_mask, **kwargs):
        """BNPO-style token-mean: sum over all response tokens / total token count."""
        return (per_token_loss * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)

    def streaming_normalizer(self, inputs):
        if not self.supports_streaming:
            raise NotImplementedError(self.streaming_unsupported_reason)
        token_counts = [
            int(model_input['labels'].ne(self.ignore_index).sum().item()) if hasattr(model_input['labels'], 'ne') else
            sum(int(token != self.ignore_index) for token in model_input['labels']) for model_input in inputs
        ]
        units = float(sum(token_counts))
        return units, units

    def micro_batch_scale(self, inputs, indices):
        token_counts = [
            int(model_input['labels'].ne(self.ignore_index).sum().item()) if hasattr(model_input['labels'], 'ne') else
            sum(int(token != self.ignore_index) for token in model_input['labels']) for model_input in inputs
        ]
        total = sum(token_counts)
        return sum(token_counts[index] for index in indices) / total if total else 0.0

    def _student_logps_and_mask(self, inputs: Dict, outputs: Dict):
        """Return ``(logps, loss_mask)`` for the student's on-policy response tokens.

        ``logps`` from ``outputs['logps']`` when already harvested, else recomputed from logits
        via the no-shift selective log-softmax (labels are pre-shifted at encode time).
        ``loss_mask`` is ``(labels != ignore_index)`` — the exact frame the k3 estimator and any
        teacher alignment must share.
        """
        import torch

        labels = inputs.get('labels')
        assert labels is not None, "inputs must contain 'labels'"
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)

        logps = outputs.get('logps')
        loss_mask = (labels != self.ignore_index).bool()
        if logps is None:
            from twinkle.utils.torch_utils import selective_log_softmax
            logits = outputs.get('logits')
            if logits.shape[1] != labels.shape[1]:
                logits = logits[:, -labels.shape[1]:]
            masked_labels = labels.clone()
            masked_labels[~loss_mask] = 0
            logps = selective_log_softmax(logits, masked_labels)
        return logps, loss_mask

    def _per_token_distill_loss(self, teacher: 'torch.Tensor', logps: 'torch.Tensor') -> 'torch.Tensor':
        """The sampled-token k3 distillation surrogate.

        ``teacher`` must already be aligned to ``logps``' frame and detached. ``r = teacher - logps``
        (reverse=True), clamped to guard ``exp`` overflow, then ``exp(r) - r - 1 >= 0``. Its gradient
        w.r.t. the student log-prob is ``1 - exp(r)``: teacher-preferred tokens pull the student up.
        """
        import torch

        r = teacher - logps if self.reverse else logps - teacher
        r = torch.clamp(r, min=-10.0, max=10.0)
        return torch.exp(r) - r - 1

    def __call__(
        self,
        inputs: Dict,
        outputs: Dict,
        *,
        teacher_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        ref_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        **kwargs,
    ) -> LossOutput:
        logps, loss_mask = self._student_logps_and_mask(inputs, outputs)
        device = logps.device

        # Teacher log-probs: prefer the dedicated kwarg, else reuse the reference channel.
        teacher = teacher_logps if teacher_logps is not None else ref_logps
        # Without a teacher this is a no-op that still flows through autograd, so ref-only / eval
        # forwards do not crash and DDP/FSDP never see unused parameters.
        if teacher is None:
            return LossOutput(loss=logps.sum() * 0.0, num_tokens=0)

        teacher = self._pad_and_align_to_batch(teacher, loss_mask, device, logps.dtype)
        teacher = teacher.detach()

        per_token_loss = self._per_token_distill_loss(teacher, logps)
        loss = self._aggregate_loss(per_token_loss, loss_mask, **kwargs)
        return LossOutput(loss=loss, num_tokens=0)

# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

from twinkle.data_format import LossOutput
from twinkle.loss.opsd import OPSDLoss

if TYPE_CHECKING:
    import torch


class MOPDLoss(OPSDLoss):
    """Multi-Teacher On-Policy Distillation (MOPD) loss.

    Generalizes OPSD to K teachers scoring the SAME student on-policy rollout. The K response-only
    log-prob channels are fused into ONE mixture target before the k3 surrogate:
    ``teacher_logp_mix = logsumexp_k(teacher_logp_k + log w_k)`` (a weighted probability mixture,
    not a geometric mean / product-of-experts), then pulled with OPSD's k3 form
    (``exp(r) - r - 1``), aggregated BNPO-style.

    Contract:
        * ``teacher_logps``: non-empty list of K channels, each a ``torch.Tensor`` or
          ``List[List[float]]`` in RESPONSE-ONLY form (one log-prob per trainable token); all
          channels must describe the SAME tokens so they align to one shared mask.
        * ``teacher_weights``: optional length-K non-negative weights normalized to sum 1;
          ``None`` means uniform ``1/K``; the pre-normalization sum must be positive.
        * A single bare Tensor / ``List[List[float]]`` teacher (OPSD's own forms) is delegated to
          ``OPSDLoss.__call__`` unchanged, so MOPD is a strict superset of OPSD.
    """

    def micro_batch_kwargs(self, kwargs, indices, batch_size):
        from twinkle.model.micro_batch import select_batch

        selected = super().micro_batch_kwargs(kwargs, indices, batch_size)
        channels = kwargs.get("teacher_logps")
        if self._is_multi_teacher(channels):
            selected["teacher_logps"] = [select_batch(channel, indices, batch_size) for channel in channels]
        if "teacher_weights" in kwargs:
            selected["teacher_weights"] = kwargs["teacher_weights"]
        return selected

    def _is_multi_teacher(self, teacher_logps) -> bool:
        """True iff ``teacher_logps`` is the MOPD list-of-K-channels form (not an OPSD single teacher).

        Discriminated by the depth/type of the FIRST element (both forms are lists):
          * ``torch.Tensor`` / ``List[List[float]]`` -> single teacher (OPSD).
          * ``List[Tensor]`` / ``List[List[List[float]]]`` / ``List[List[Tensor]]`` -> multi-teacher.
        Empty/None falls through to ``OPSDLoss`` (missing teacher -> zero-loss autograd no-op).
        """
        import torch

        if teacher_logps is None or isinstance(teacher_logps, torch.Tensor):
            return False
        if not isinstance(teacher_logps, (list, tuple)) or len(teacher_logps) == 0:
            return False
        first = teacher_logps[0]
        if isinstance(first, torch.Tensor):
            return True
        if isinstance(first, (list, tuple)) and len(first) > 0:
            # Single teacher per-sample form is List[List[float]] (numbers inside); multi-teacher is a
            # deeper list whose first element is itself a sequence/tensor, not a bare number.
            return not isinstance(first[0], (int, float))
        return False

    def _normalize_teacher_weights(self, teacher_weights, num_teachers, device, dtype) -> 'torch.Tensor':
        """Return length-``num_teachers`` weights that are non-negative and sum to 1.

        ``None`` -> uniform ``1/K``. Otherwise validates the weights align one-to-one with the teacher
        channels, rejects negatives and a non-positive total (fail loudly rather than silently emit
        ``log(0) = -inf`` or a zero-gradient mixture), then normalizes.
        """
        import torch

        if teacher_weights is None:
            return torch.full((num_teachers, ), 1.0 / num_teachers, device=device, dtype=dtype)

        weights = torch.as_tensor(teacher_weights, device=device, dtype=dtype).flatten()
        if weights.numel() != num_teachers:
            raise ValueError(f'teacher_weights has {weights.numel()} entries but there are '
                             f'{num_teachers} teacher channels; they must align one-to-one.')
        if torch.any(weights < 0):
            raise ValueError('teacher_weights must be non-negative.')
        total = weights.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ValueError(f'teacher_weights must sum to a positive finite value, got {float(total)}.')
        return weights / total

    def __call__(
        self,
        inputs: Dict,
        outputs: Dict,
        *,
        teacher_logps: Optional[Union['torch.Tensor', Sequence]] = None,
        teacher_weights: Optional[Sequence[float]] = None,
        ref_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        **kwargs,
    ) -> LossOutput:
        if isinstance(teacher_logps, dict):
            teacher_logps = list(teacher_logps.values())
        # Single-teacher / missing-teacher inputs are OPSD's contract verbatim -- delegate so MOPD is a
        # strict superset and the two losses are drop-in interchangeable at a call site.
        if teacher_logps is None or not self._is_multi_teacher(teacher_logps):
            return super().__call__(
                inputs, outputs, teacher_logps=teacher_logps, ref_logps=ref_logps, **kwargs)

        import torch

        logps, loss_mask = self._student_logps_and_mask(inputs, outputs)
        device = logps.device

        num_teachers = len(teacher_logps)
        weights = self._normalize_teacher_weights(teacher_weights, num_teachers, device, logps.dtype)

        # Weighted probability mixture in log space: logsumexp_k(teacher_logp_k + log w_k).
        # Zero-weight teachers are skipped so they never contribute log(0) = -inf.
        weighted_channels: List['torch.Tensor'] = []
        for k in range(num_teachers):
            weight = weights[k]
            if float(weight) <= 0.0:
                continue
            aligned = self._pad_and_align_to_batch(teacher_logps[k], loss_mask, device, logps.dtype)
            weighted_channels.append(aligned.detach() + torch.log(weight))
        teacher_mix = torch.logsumexp(torch.stack(weighted_channels, dim=0), dim=0)

        per_token_loss = self._per_token_distill_loss(teacher_mix, logps)
        loss = self._aggregate_loss(per_token_loss, loss_mask, **kwargs)
        return LossOutput(loss=loss, num_tokens=0)

# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Union

from twinkle.data_format import LossOutput
from twinkle.loss.base import Loss
from twinkle.loss.utils import count_loss_tokens
from twinkle.utils.torch_utils import selective_log_softmax

if TYPE_CHECKING:
    import torch


class GRPOLoss(Loss):
    """
    GRPO (Group Relative Policy Optimization) Loss.

    Args:
        epsilon: Clipping epsilon for PPO objective (lower bound)
        epsilon_high: Clipping epsilon for high importance sampling ratio (upper bound)
        beta: KL penalty coefficient (0.0 = no KL penalty)
        entropy_coef: Entropy bonus coefficient (0.0 = disabled). When > 0, the loss
            subtracts ``entropy_coef * H(pi)`` per token to encourage exploration and
            prevent mode-collapse / repetition. Requires the model forward to supply
            ``outputs['entropies']`` — enabled automatically via ``require_entropy``.
        ignore_index: Index to ignore in labels (default: -100)
    """

    def __init__(
        self,
        epsilon: float = 0.2,
        epsilon_high: Optional[float] = None,
        beta: float = 0.0,
        entropy_coef: float = 0.0,
        ignore_index: int = -100,
        enable_sampling_replay: bool = False,
        *,
        # -- advanced on-policy controls --------------------------------------------------------
        # All default to "off": a GRPOLoss built with none of them is byte-for-byte the plain surrogate.
        importance_sampling_level: str = 'token',
        delta: Optional[float] = None,
        top_entropy_quantile: float = 1.0,
        log_entropy: bool = False,
        rollout_importance_sampling_mode: Optional[str] = None,
        rollout_importance_sampling_threshold: float = 2.0,
        log_rollout_offpolicy_metrics: bool = False,
        off_policy_sequence_mask_delta: Optional[float] = None,
        overlong_filter: bool = False,
        loss_type: str = 'grpo',
        fipo_decay_rate: float = 32.0,
        fipo_clip_range: Optional[float] = 0.2,
        fipo_clip_high_only: bool = True,
        fipo_safety_threshold: Optional[float] = 4.0,
        sdar_loss_coef: float = 0.0,
        sdar_gate_beta: float = 5.0,
        score_centering: bool = False,
        score_centering_top_k: Optional[int] = None,
        **kwargs,
    ):
        self.epsilon = epsilon
        self.epsilon_high = epsilon_high if epsilon_high is not None else epsilon
        self.beta = beta
        self.entropy_coef = entropy_coef
        self.enable_sampling_replay = enable_sampling_replay
        if enable_sampling_replay and beta != 0.0:
            raise ValueError('sampling replay does not support a GRPO KL penalty (beta must be 0)')
        if enable_sampling_replay and entropy_coef != 0.0:
            raise ValueError('sampling replay does not support a GRPO entropy bonus')
        self.ignore_index = ignore_index

        self.importance_sampling_level = importance_sampling_level
        self.delta = delta
        self.top_entropy_quantile = top_entropy_quantile
        self.log_entropy = log_entropy
        self.rollout_importance_sampling_mode = rollout_importance_sampling_mode
        self.rollout_importance_sampling_threshold = rollout_importance_sampling_threshold
        self.log_rollout_offpolicy_metrics = log_rollout_offpolicy_metrics
        self.off_policy_sequence_mask_delta = off_policy_sequence_mask_delta
        self.overlong_filter = overlong_filter
        self.loss_type = loss_type
        self.fipo_gamma = 2.0**(-1.0 / fipo_decay_rate)
        self.fipo_clip_range = fipo_clip_range
        self.fipo_clip_high_only = fipo_clip_high_only
        self.fipo_safety_threshold = fipo_safety_threshold
        self.sdar_loss_coef = sdar_loss_coef
        self.sdar_gate_beta = sdar_gate_beta
        # ``_advanced`` selects the configured surrogate pipeline (see ``_configured_grpo``);
        # ``importance_sampling_level`` alone stays on the base path and does not set it.
        self._advanced = (
            loss_type == 'fipo' or delta is not None or top_entropy_quantile < 1.0 or log_entropy or overlong_filter
            or rollout_importance_sampling_mode is not None or log_rollout_offpolicy_metrics
            or off_policy_sequence_mask_delta is not None)
        # ``_distill_wrap`` marks the SDAR auxiliary objective, which reads the rollout logits/logps.
        self._distill_wrap = sdar_loss_coef > 0.0
        # The configured pipeline never calls ``_reduce_loss``, so pairing it with a variant whose
        # objective lives in an overridden ``_reduce_loss`` would silently downgrade it; refuse here.
        if self._advanced and type(self)._reduce_loss is not GRPOLoss._reduce_loss:
            raise ValueError(
                f'{type(self).__name__} is a group-/sequence-level objective (it overrides `_reduce_loss`) '
                'that the advanced GRPO ratio/entropy/rollout controls would bypass. Drop the conflicting '
                'control (importance_sampling_level / delta / top_entropy_quantile / log_entropy / '
                'overlong_filter / rollout_importance_sampling_mode / log_rollout_offpolicy_metrics / '
                'off_policy_sequence_mask_delta / fipo) to use this loss_type.')
        # Gate the expensive forward paths: entropy for the bonus OR the advanced entropy
        # logging/filtering; logits for the SDAR auxiliary term.
        self.require_entropy = entropy_coef > 0.0 or log_entropy or top_entropy_quantile < 1.0
        self.score_centering = score_centering
        self.score_centering_top_k = score_centering_top_k
        if score_centering and loss_type != 'gpg':
            raise ValueError('score_centering requires loss_type="gpg" (pure REINFORCE).')
        if score_centering and score_centering_top_k is None:
            raise ValueError('score_centering requires score_centering_top_k.')
        if score_centering and self._advanced:
            raise ValueError('score_centering composes only with the base GPG surrogate; drop the advanced controls.')
        self.require_logits = self._distill_wrap or score_centering

    def micro_batch_scale(self, inputs, indices):
        return len(indices) / len(inputs)

    @property
    def supports_streaming(self) -> bool:
        if self._distill_wrap:
            return False
        if self.top_entropy_quantile < 1.0:
            return False
        if self.loss_type == 'fipo':
            return False
        return True

    @property
    def streaming_unsupported_reason(self) -> str:
        if self._distill_wrap:
            return 'GRPOLoss with the SDAR distillation term mixes sequence-mean and token-mean objectives.'
        if self.top_entropy_quantile < 1.0:
            return ('top_entropy_quantile selects a threshold inside each local micro-batch; '
                    'chunk boundaries change the mask.')
        if self.loss_type == 'fipo':
            return ('FIPO applies a token-mean reduction whose active-token denominator is not '
                    'available before the loss is evaluated.')
        return ''

    def streaming_normalizer(self, inputs):
        """GRPO's base reduction is the mean over complete sequences."""
        if not self.supports_streaming:
            raise NotImplementedError(self.streaming_unsupported_reason)
        units = float(len(inputs))
        return units, units

    def _compute_log_importance_weights(
        self,
        per_token_logps: 'torch.Tensor',
        per_token_old_logps: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """Compute log importance sampling weights at ``self.importance_sampling_level``.

          * ``'token'`` (default): per-token log ratio.
          * ``'sequence'``: the mask-averaged log ratio broadcast to every token (GSPO).
          * ``'sequence_token'``: GSPO-token -- grad flows through the per-token logp while the
            sequence weight rides along detached (``logp - sg[logp] + sg[seq]``).

        Args:
            per_token_logps: [batch, seq_len] current policy log probabilities
            per_token_old_logps: [batch, seq_len] old policy log probabilities
            loss_mask: [batch, seq_len] mask for valid tokens

        Returns:
            log_weights: [batch, seq_len] log importance weights
        """
        import torch
        log_ratio = per_token_logps - per_token_old_logps
        # Clamp for numerical stability (±5 bounds ratio to [exp(-5), exp(5)] ≈ [0.007, 148])
        log_ratio = torch.clamp(log_ratio, min=-5.0, max=5.0)
        if self.importance_sampling_level == 'token':
            return log_ratio
        sequence = ((log_ratio * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)).unsqueeze(-1)
        if self.importance_sampling_level == 'sequence':
            return sequence
        if self.importance_sampling_level == 'sequence_token':
            return per_token_logps - per_token_logps.detach() + sequence.detach()
        raise ValueError(f'Unknown importance_sampling_level={self.importance_sampling_level!r}. '
                         "Expected 'token', 'sequence' or 'sequence_token'.")

    def _compute_per_token_loss(
        self,
        ratio: 'torch.Tensor',
        advantages: 'torch.Tensor',
        per_token_logps: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """
        Compute per-token loss with PPO clipping.

        Override this method in subclasses for different loss formulations.

        Args:
            ratio: [batch, seq_len] importance sampling ratio
            advantages: [batch, 1] or [batch, seq_len] advantage values (already expanded)
            per_token_logps: [batch, seq_len] current policy log probabilities

        Returns:
            per_token_loss: [batch, seq_len] loss for each token
        """
        import torch
        clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon_high)
        loss1 = ratio * advantages
        loss2 = clipped_ratio * advantages
        return -torch.min(loss1, loss2)

    def _aggregate_loss(
        self,
        per_token_loss: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        **kwargs,
    ) -> 'torch.Tensor':
        """
        Aggregate per-token loss to scalar.

        Override this method in subclasses for different normalization.
        Default: mean over sequences, then mean over batch.

        Args:
            per_token_loss: [batch, seq_len] per-token loss values
            loss_mask: [batch, seq_len] mask for valid tokens
            **kwargs: Additional arguments for subclass implementations

        Returns:
            loss: scalar loss value
        """
        # Per-sequence mean, then batch mean (aligned with Swift/TRL GRPO).
        # Each sequence contributes equally regardless of length.
        return ((per_token_loss * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)).mean()

    def _loss_num_tokens(self, loss_mask: 'torch.Tensor'):
        """Token denominator reported in ``LossOutput.num_tokens``.

        0 (default) => PER-TOKEN-MEAN accumulation (each micro/dp group equal-weighted);
        returning ``Σmask`` selects the SUM-loss path => strict global token-mean, invariant
        to how the batch is split into micro/dp groups.
        """
        return 0

    def _pad_and_align_to_batch(
        self,
        data: 'Union[torch.Tensor, List, np.ndarray]',
        mask: 'torch.Tensor',
        device: 'torch.device',
        dtype: 'torch.dtype',
        fill_value: float = 0.0,
    ) -> 'torch.Tensor':
        """Align data to mask: scalars broadcast, sequences scatter.

        Two per-sample sequence forms, disambiguated by length:
          * Response-only (e.g. ``old_logps`` from vLLM): length equals the number of trainable
            positions in ``mask[i]``; scattered directly onto those positions.
          * Full-sequence (e.g. ``ref_logps``): every trainable mask position must exist in the
            row; rows need not include the batch's right-padding.

        Any other length triggers a hard assert — never silently truncate (misaligns IS ratios).
        """
        import torch

        batch_size, seq_len = mask.shape

        # Convert to tensor if possible
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data)
        if isinstance(data, torch.Tensor):
            data = data.to(device=device, dtype=dtype)
            if data.shape == (batch_size, seq_len):
                return data  # Already aligned
            if data.dim() == 1:
                data = data.unsqueeze(1)
            if data.shape[1] == 1:
                assert data.shape[0] == batch_size, (
                    f'scalar broadcast expects data.shape[0]==batch_size, '
                    f'got data.shape={tuple(data.shape)} mask.shape={(batch_size, seq_len)}')
                fill = torch.full((batch_size, seq_len), fill_value, dtype=dtype, device=device)
                expanded = data.expand(batch_size, seq_len)
                return torch.where(mask, expanded, fill)
            # A 2D tensor must carry exactly this batch's rows: extra rows used to be
            # silently dropped (misaligned loss) and missing rows raised a bare IndexError.
            assert data.shape[0] == batch_size, (f'2D alignment input has {data.shape[0]} rows but the mask batch is '
                                                 f'{batch_size}: {tuple(data.shape)} vs mask {tuple(mask.shape)}')
            data = [data[i] for i in range(batch_size)]  # To list

        # Handle list (scalars or sequences)
        if isinstance(data, (list, tuple)):
            if all(isinstance(x, (int, float)) for x in data):  # Flat scalars
                return self._pad_and_align_to_batch(
                    torch.tensor(data, dtype=dtype, device=device), mask, device, dtype, fill_value)
            data = [torch.as_tensor(s, dtype=dtype, device=device) for s in data]

        # Scatter sequences
        result = torch.full((batch_size, seq_len), fill_value, dtype=dtype, device=device)
        for i, sample in enumerate(data):
            sample = sample.flatten()
            pos = mask[i].nonzero(as_tuple=True)[0]
            n_pos = len(pos)
            n_sample = sample.numel()
            last_pos = int(pos[-1].item()) if n_pos else -1
            if not self._alignment_supported(n_pos, n_sample, last_pos):
                self._raise_alignment_mismatch(i, n_pos, n_sample, seq_len)

            if n_sample == 1:
                result[i, pos] = sample.item()
            elif n_sample == n_pos:
                # Response-only form (e.g. old_logps from vLLM).
                result[i, pos] = sample
            else:
                # Variable-length full-sequence form: per-sample RL fields may be unpadded;
                # valid when every selected mask position exists in this row.
                result[i, pos] = sample[pos]

        return result

    @staticmethod
    def _alignment_supported(n_pos: int, n_sample: int, last_pos: int) -> bool:
        """Whether one ragged row fits the response-only or full-sequence form."""
        return (n_sample == 1 or n_sample == n_pos or n_pos == 0 or (n_sample > 0 and last_pos < n_sample))

    @staticmethod
    def _raise_alignment_mismatch(sample_index: int, n_pos: int, n_sample: int, seq_len: int):
        raise AssertionError(f'data/mask length mismatch at sample {sample_index}: '
                             f'n_pos={n_pos}, n_sample={n_sample}, seq_len={seq_len} '
                             '(expected n_sample == n_pos for response-only form, or all masked positions '
                             'to exist in the per-sample full-sequence form)')

    @staticmethod
    def _alignment_rows(data, batch_size: int):
        """Return one row per sample, or None when the shape is not attributable."""
        import numpy as np
        import torch

        if torch.is_tensor(data):
            if data.dim() == 1 and data.shape[0] == batch_size:
                return [data[index].reshape(1) for index in range(batch_size)]
            if data.dim() >= 2 and data.shape[0] == batch_size:
                return list(data)
            return None
        if isinstance(data, np.ndarray):
            return GRPOLoss._alignment_rows(torch.as_tensor(data), batch_size)
        if isinstance(data, (list, tuple)) and len(data) == batch_size:
            return list(data)
        return None

    def validate_inputs(self, inputs, *, old_logps=None, ref_logps=None, advantages=None, **kwargs) -> None:
        """Reject ragged per-sample lengths before any rank starts its forward.

        The same check inside the loss runs per rank; raising there lets one rank return while
        the others enter the DDP backward collective and deadlock. Validating the full unsliced
        batch first makes every rank fail together.
        """
        import torch

        if old_logps is None and ref_logps is None and advantages is None:
            return
        samples = inputs if isinstance(inputs, list) else [inputs]
        if not samples:
            return
        for data in (old_logps, ref_logps, advantages):
            if data is None:
                continue
            rows = self._alignment_rows(data, len(samples))
            if rows is None:
                # The shape does not map one row per sample; the in-loss check
                # remains the only applicable validation for this batch.
                continue
            for index, (sample, row) in enumerate(zip(samples, rows)):
                if not isinstance(sample, dict):
                    continue
                labels = sample.get('labels')
                if labels is None:
                    continue
                if not torch.is_tensor(labels):
                    labels = torch.as_tensor(labels)
                if labels.dim() == 1:
                    labels = labels.unsqueeze(0)
                mask = self._resolve_loss_mask(sample, labels)[0]
                pos = mask.nonzero(as_tuple=True)[0]
                row_tensor = row if torch.is_tensor(row) else torch.as_tensor(row)
                n_sample = row_tensor.numel()
                n_pos = len(pos)
                last_pos = int(pos[-1].item()) if n_pos else -1
                if not self._alignment_supported(n_pos, n_sample, last_pos):
                    self._raise_alignment_mismatch(index, n_pos, n_sample, labels.shape[-1])

    def _resolve_loss_mask(self, inputs: Dict, labels: 'torch.Tensor') -> 'torch.Tensor':
        """Positions this loss may score: trainable *and* log-prob-bearing.

        Turns produced outside the sampled policy carry ``completion_mask == 0`` and are
        excluded here (yet still trainable for SFT). Without ``completion_mask`` the mask
        degenerates to ``labels != ignore_index``.
        """
        import torch
        trainable = (labels != self.ignore_index).bool()
        completion_mask = inputs.get('completion_mask')
        if completion_mask is None:
            return trainable
        if not torch.is_tensor(completion_mask):
            completion_mask = torch.as_tensor(completion_mask)
        completion_mask = completion_mask.to(trainable.device)
        if completion_mask.dim() == 1:
            completion_mask = completion_mask.unsqueeze(0)
        if completion_mask.shape != trainable.shape:
            raise ValueError(f'completion_mask shape {tuple(completion_mask.shape)} does not match labels shape '
                             f'{tuple(trainable.shape)}. A misaligned mask would apply importance ratios to '
                             'the wrong tokens, so it is refused rather than broadcast.')
        loss_mask = trainable & completion_mask.bool()
        if self.enable_sampling_replay and not bool((loss_mask == trainable).all()):
            raise ValueError('sampling replay does not support turns generated outside the sampled policy: '
                             'they are trainable but have no sampling mask to replay against.')
        return loss_mask

    def _base_grpo(
        self,
        inputs: Dict,
        outputs: Dict,
        *,
        old_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        ref_logps: Optional['torch.Tensor'] = None,
        advantages: Optional[Union['torch.Tensor', List[float], np.ndarray]] = None,
        **kwargs,
    ):
        """
        Compute GRPO loss.

        Args:
            inputs: Dict containing 'labels' [batch, seq_len].
                In packing mode, the processor has already unpacked
                logps and labels to [num_sequences, max_seq_len].
            outputs: Dict containing either:
                - 'logps': [batch, seq_len] pre-computed log probs, OR
                - 'logits': [batch, seq_len, vocab] from which logps will be computed
            old_logps: [batch, seq_len] or List[List[float]] log probs from old/sampling policy.
                      Can have ragged per-sample lengths — will be padded and aligned
                      automatically.  If None, uses current logps (on-policy, ratio=1).
            ref_logps: Optional [batch, seq_len] reference model log probs for KL penalty.
                      Same padding/alignment rules as old_logps.
            advantages: advantage values
            **kwargs: Additional arguments
        """
        import torch
        if self.enable_sampling_replay:
            if old_logps is None:
                raise ValueError('old_logps are required when sampling replay is enabled')
        labels = inputs.get('labels')
        assert labels is not None, "inputs must contain 'labels'"
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)

        logps = outputs.get('logps')
        if self.enable_sampling_replay and logps is None:
            raise RuntimeError('sampling replay logps must be computed by the model forward')
        loss_mask = self._resolve_loss_mask(inputs, labels)
        if logps is None:
            logits = outputs.get('logits')
            if logits.shape[1] != labels.shape[1]:
                # some mllm return logits with image tokens, exclude here
                logits = logits[:, -labels.shape[1]:]
            masked_labels = labels.clone()
            masked_labels[~loss_mask] = 0
            logps = selective_log_softmax(logits, masked_labels)

        device = logps.device

        # ── Prepare old_logps ────────────────────────────────────────────
        # old_logps may be ragged response-only log-probs; _pad_and_align_logps scatters them via loss_mask.
        if old_logps is None:
            old_logps = logps.detach()
        else:
            old_logps = self._pad_and_align_to_batch(
                old_logps,
                loss_mask,
                device,
                logps.dtype,
            )

        # ── Prepare ref_logps (same treatment) ──────────────────────────
        if ref_logps is not None:
            ref_logps = self._pad_and_align_to_batch(
                ref_logps,
                loss_mask,
                device,
                logps.dtype,
            )

        # Without advantages (eval / ref-only forward) return a zero loss that stays autograd-connected
        # so DDP/FSDP do not see unused params and callers can harvest outputs['logps'].
        if advantages is None:
            zero = logps.sum() * 0.0
            return LossOutput(loss=zero, num_tokens=0)

        advantages = self._pad_and_align_to_batch(
            advantages,
            loss_mask,
            device,
            logps.dtype,
        )

        # ── Compute loss ────────────────────────────────────────────────
        log_importance_weights = self._compute_log_importance_weights(logps, old_logps, loss_mask)
        return self._reduce_loss(logps, old_logps, ref_logps, advantages, loss_mask, log_importance_weights, outputs,
                                 **kwargs)

    def _reduce_loss(
        self,
        logps: 'torch.Tensor',
        old_logps: 'torch.Tensor',
        ref_logps: Optional['torch.Tensor'],
        advantages: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        log_importance_weights: 'torch.Tensor',
        outputs: Dict,
        **kwargs,
    ) -> LossOutput:
        """Reduce the per-token importance weights to the scalar ``LossOutput``.

        Extension seam for objectives that reshape the surrogate at the sequence/group level
        (e.g. ``REALLoss``). The base implementation is the standard clipped PPO surrogate plus
        the optional KL penalty and entropy bonus, aggregated by ``_aggregate_loss``.
        """
        import torch
        topk_ids = kwargs.pop('rollout_topk_ids', None)
        topk_logps = kwargs.pop('rollout_topk_logps', None)
        ratio = torch.exp(log_importance_weights)

        per_token_loss = self._compute_per_token_loss(ratio, advantages, logps)

        if self.beta > 0.0 and ref_logps is not None:
            per_token_kl = (torch.exp(ref_logps - logps) - (ref_logps - logps) - 1)
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.entropy_coef > 0.0:
            entropies = outputs.get('entropies')
            assert entropies is not None, ('entropy_coef > 0 requires outputs[\'entropies\'] — make sure the '
                                           "loss instance's require_entropy flag was set before the forward call.")
            # entropies may come in fp32 from the kernel; cast to match logps dtype
            # so the final per_token_loss stays consistent (bf16 under amp).
            per_token_loss = per_token_loss - self.entropy_coef * entropies.to(per_token_loss.dtype)

        channel_loss = None
        if self.score_centering:
            centering, sampler_mass, train_mass = self._score_centering_term(outputs, loss_mask, topk_ids, topk_logps)
            per_token_loss = per_token_loss + advantages * centering.to(per_token_loss.dtype)
            count = loss_mask.sum().detach().float()
            channel_loss = {
                'score_centering': torch.stack((centering.sum().detach().float(), count)),
                'score_centering_sampler_head_mass': torch.stack((sampler_mass.sum(), count)),
                'score_centering_train_head_mass': torch.stack((train_mass.sum(), count)),
            }

        loss = self._aggregate_loss(per_token_loss, loss_mask, **kwargs)

        result = LossOutput(loss=loss, num_tokens=self._loss_num_tokens(loss_mask))
        if channel_loss is not None:
            result['channel_loss'] = channel_loss
        return result

    def _score_centering_term(self, outputs, loss_mask, topk_ids, topk_logps):
        import torch

        from .score_centering import align_rollout_topk, score_centering_correction, topk_log_probs_from_logits

        logits = outputs.get('logits')
        if logits is None:
            raise RuntimeError('score_centering requires full-vocabulary training logits.')
        if logits.shape[1] != loss_mask.shape[1]:
            logits = logits[:, -loss_mask.shape[1]:]
        ids, sampler_logps = align_rollout_topk(topk_ids, topk_logps, loss_mask, self.score_centering_top_k)
        train_head_logps = topk_log_probs_from_logits(logits[loss_mask], ids)
        correction, sampler_mass, train_mass = score_centering_correction(train_head_logps, sampler_logps)
        centering = torch.zeros(loss_mask.shape, device=correction.device, dtype=correction.dtype)
        centering[loss_mask] = correction
        return centering, sampler_mass, train_mass

    # ── Advanced on-policy controls ────────────────────────────────────────────
    # Legacy numerics (±20 log-ratio clamp, clamped k3 ref-KL) kept separate from the base path's ±5/unclamped KL.

    def __call__(
        self,
        inputs: Dict,
        outputs: Dict,
        *,
        old_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        ref_logps: Optional['torch.Tensor'] = None,
        advantages: Optional[Union['torch.Tensor', List[float], np.ndarray]] = None,
        rollout_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        rollout_topk_ids: Optional[List] = None,
        rollout_topk_logps: Optional[List] = None,
        truncated: Optional[List[bool]] = None,
        teacher_logps: Optional[Union['torch.Tensor', List[List[float]]]] = None,
        **kwargs,
    ):
        """Compute the GRPO loss, applying any advanced controls this instance was built with.

        The extra keyword arguments are supplied by the RL training loop for every GRPO step (so the
        signature is stable whether or not a control is active): ``rollout_logps`` (the sampler's own
        log-probs, for truncated-IS correction and off-policy diagnostics), ``truncated`` (per-row
        overlong flags), and ``teacher_logps`` (SDAR's privileged teacher). With every control off this
        is exactly :meth:`_base_grpo`.
        """
        if not (self._advanced or self._distill_wrap):
            return self._base_grpo(
                inputs,
                outputs,
                old_logps=old_logps,
                ref_logps=ref_logps,
                advantages=advantages,
                rollout_topk_ids=rollout_topk_ids,
                rollout_topk_logps=rollout_topk_logps,
                **kwargs)

        if self._advanced:
            result = self._configured_grpo(
                inputs,
                outputs,
                old_logps=old_logps,
                ref_logps=ref_logps,
                advantages=advantages,
                rollout_logps=rollout_logps,
                truncated=truncated,
                **kwargs)
        else:
            result = self._base_grpo(
                inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages, **kwargs)

        loss = result['loss']
        channel_loss = result.get('channel_loss')
        if self._distill_wrap:
            loss = self._add_sdar(loss, inputs, outputs, teacher_logps)
            result = LossOutput(loss=loss, num_tokens=0)
        else:
            result = LossOutput(loss=loss, num_tokens=result['num_tokens'])
        if channel_loss is not None:
            result['channel_loss'] = channel_loss
        return result

    def _configured_grpo(
        self,
        inputs: Dict,
        outputs: Dict,
        *,
        old_logps=None,
        ref_logps=None,
        advantages=None,
        rollout_logps=None,
        truncated=None,
        **kwargs,
    ) -> LossOutput:
        """The configured surrogate: dual-clip / entropy / FIPO / rollout-IS / off-policy controls.

        Requires ``outputs['logps']`` (the forward supplies them under ``require_logps``) and scores the
        trainable positions given by ``labels`` alone -- matching the ported legacy path, which does not
        intersect with ``completion_mask`` the way the base :meth:`_resolve_loss_mask` does.
        """
        import torch
        labels = inputs['labels']
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        logps = outputs.get('logps')
        if logps is None:
            raise RuntimeError('The advanced GRPO controls require outputs["logps"].')
        alignment_mask = labels.ne(self.ignore_index)
        device, dtype = logps.device, logps.dtype
        old = (
            logps.detach()
            if old_logps is None else self._pad_and_align_to_batch(old_logps, alignment_mask, device, dtype))
        if advantages is None:
            # Mirror _base_grpo's zero-loss contract: a probe without advantages stays
            # autograd-connected instead of crashing the advanced controls.
            return LossOutput(loss=logps.sum() * 0.0, num_tokens=0)
        advantages = self._pad_and_align_to_batch(advantages, alignment_mask, device, dtype)
        mask = alignment_mask.clone()

        channel_loss: Dict[str, 'torch.Tensor'] = {}
        entropy_mask = None
        if self.require_entropy:
            entropies = outputs.get('entropies')
            if entropies is None:
                raise RuntimeError('Entropy logging/filtering requires outputs["entropies"].')
            if self.log_entropy:
                count = alignment_mask.sum().detach().float()
                channel_loss['entropy'] = torch.stack(((entropies * alignment_mask).sum().detach().float(), count))
            if self.top_entropy_quantile < 1.0 and alignment_mask.any():
                # The entropy threshold is local to the current micro-batch.
                threshold = torch.quantile(entropies[alignment_mask].float(), 1.0 - self.top_entropy_quantile)
                entropy_mask = entropies.ge(threshold)

        if self.overlong_filter and truncated is not None:
            # Overlong completions are excluded only when overlong_filter is on; with the filter off
            # a truncated completion still trains on its generated tokens (masking would zero its gradient).
            truncated_mask = torch.as_tensor(truncated, dtype=torch.bool, device=device).reshape(-1, 1)
            mask = mask & ~truncated_mask

        log_ratio, ratio = self._advanced_importance_weights(logps, old, mask)
        per_token_loss = self._dual_clip_per_token_loss(ratio, advantages, logps)
        if self.loss_type == 'fipo':
            per_token_loss = per_token_loss * self._fipo_weights(log_ratio, ratio, advantages, mask)
        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if self.beta > 0.0 and ref_logps is not None:
            ref = self._pad_and_align_to_batch(ref_logps, alignment_mask, device, dtype)
            ref_delta = torch.clamp(ref - logps, min=-20.0, max=20.0)
            per_token_kl = torch.clamp(torch.exp(ref_delta) - ref_delta - 1.0, min=-10.0, max=10.0)
            per_token_loss = per_token_loss + self.beta * per_token_kl

        rollout = None
        if rollout_logps is not None:
            rollout = self._pad_and_align_to_batch(rollout_logps, alignment_mask, device, dtype)
            rollout_log_ratio = old - rollout
            if self.log_rollout_offpolicy_metrics:
                count = mask.sum().detach().float()
                channel_loss['rollout_log_ratio'] = torch.stack(
                    ((rollout_log_ratio.abs() * mask).sum().detach().float(), count))
            if self.rollout_importance_sampling_mode is not None:
                per_token_loss = per_token_loss * self._rollout_is_weights(rollout_log_ratio, mask)
        elif self.rollout_importance_sampling_mode is not None:
            raise ValueError('rollout_importance_sampling_mode requires rollout_logps from the sampler.')

        if self.off_policy_sequence_mask_delta is not None:
            old_policy = rollout if rollout is not None else old
            sequence_delta = ((old_policy - logps) * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
            sequence_advantage = (advantages * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
            keep = ~((sequence_delta > self.off_policy_sequence_mask_delta) & (sequence_advantage < 0))
            mask = mask & keep.unsqueeze(-1)

        if self.loss_type == 'fipo':
            loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            loss = self._aggregate_loss(per_token_loss, mask, **kwargs)
        result = LossOutput(loss=loss, num_tokens=0)
        if channel_loss:
            result['channel_loss'] = channel_loss
        return result

    def _advanced_importance_weights(self, logps, old_logps, mask):
        """Token / sequence / sequence-token log importance weights, plus the raw clamped log ratio.

        The raw ``log_ratio`` is returned alongside the weights because FIPO's future-KL weighting
        consumes it directly. The ±20 clamp is the legacy stability bound for this pipeline.
        """
        import torch
        log_ratio = torch.clamp(logps - old_logps, min=-20.0, max=20.0)
        if self.importance_sampling_level == 'token':
            log_weights = log_ratio
        else:
            sequence = ((log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).unsqueeze(-1)
            if self.importance_sampling_level == 'sequence':
                log_weights = sequence
            elif self.importance_sampling_level == 'sequence_token':
                # GSPO-token: grad flows through the per-token logp, the sequence weight is a constant.
                log_weights = logps - logps.detach() + sequence.detach()
            else:
                raise ValueError(f'Unknown importance_sampling_level={self.importance_sampling_level!r}.')
        return log_ratio, torch.exp(log_weights)

    def _dual_clip_per_token_loss(self, ratio, advantages, logps):
        """PPO clip with an optional dual-clip floor ``delta`` on the raw ratio (legacy ordering)."""
        import torch
        if self.delta is None or self.loss_type not in {'grpo', 'dapo', 'fipo', 'bnpo', 'dr_grpo'}:
            return self._compute_per_token_loss(ratio, advantages, logps)
        clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon_high)
        dual_clipped_ratio = torch.clamp(ratio, max=self.delta)
        return -torch.min(dual_clipped_ratio * advantages, clipped_ratio * advantages)

    def _rollout_is_weights(self, log_ratio, mask):
        """Truncated importance-sampling weights correcting the policy-vs-sampler (rollout) gap."""
        import torch
        ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
        mode = self.rollout_importance_sampling_mode
        threshold = self.rollout_importance_sampling_threshold
        if mode == 'token_truncate':
            return torch.clamp(ratio, max=threshold)
        if mode == 'token_mask':
            return torch.where(ratio <= threshold, ratio, torch.zeros_like(ratio))
        sequence = torch.exp((torch.log(ratio.clamp(min=1e-10)) * mask).sum(-1) / mask.sum(-1).clamp(min=1.0))
        if mode == 'sequence_truncate':
            return torch.clamp(sequence, max=threshold).unsqueeze(-1).expand_as(ratio)
        if mode == 'sequence_mask':
            return ratio * (sequence <= threshold).unsqueeze(-1)
        return ratio

    def _fipo_weights(self, log_ratio, ratio, advantages, mask):
        """FIPO's detached future-KL influence weight (block-matmul of the decayed future log-ratio)."""
        import torch
        future_delta = log_ratio.masked_fill(~mask, 0.0)
        if self.delta is not None:
            # Dual-clip participation: high-ratio tokens do not contribute to the future KL.
            future_delta = torch.where(ratio > self.delta, torch.zeros_like(future_delta), future_delta)
        seq_len = future_delta.shape[1]
        positions = torch.arange(seq_len, device=log_ratio.device).unsqueeze(1)
        future_kl = torch.zeros_like(future_delta)
        for start in range(0, seq_len, 128):
            end = min(seq_len, start + 128)
            block_positions = torch.arange(start, end, device=log_ratio.device).unsqueeze(0)
            distance = block_positions - positions
            decay = torch.pow(
                torch.as_tensor(self.fipo_gamma, dtype=log_ratio.dtype, device=log_ratio.device), distance.clamp(min=0))
            decay = decay * (distance >= 0).to(log_ratio.dtype)
            future_kl += torch.matmul(future_delta[:, start:end], decay.t())
        weights = torch.exp(future_kl.masked_fill(~mask, 0.0))
        if self.fipo_clip_range:
            lower = 1.0 if self.fipo_clip_high_only else 1.0 - self.fipo_clip_range
            weights = torch.clamp(weights, min=lower, max=1.0 + self.fipo_clip_range)
        if self.fipo_safety_threshold is not None:
            unsafe = (advantages < 0) & (ratio > self.fipo_safety_threshold)
            weights = torch.where(unsafe, torch.clamp(weights, min=0.8, max=1.0), weights)
        return weights.detach()

    def _add_sdar(self, loss, rl_inputs, rl_outputs, teacher_logps):
        """Add SDAR's confidence-gated teacher-distillation term on the rollout rows."""
        if teacher_logps is None or self.sdar_loss_coef <= 0:
            return loss
        from twinkle.loss.sdar import compute_sdar_loss
        student_logps = rl_outputs['logps']
        response_mask = rl_inputs['labels'].ne(self.ignore_index)
        teacher = self._pad_and_align_to_batch(teacher_logps, response_mask, student_logps.device, student_logps.dtype)
        sdar_loss, _ = compute_sdar_loss(student_logps, teacher, response_mask, self.sdar_gate_beta)
        return loss + self.sdar_loss_coef * sdar_loss


class PPOLoss(GRPOLoss):
    """PPO clipped policy loss.

    Same clipped objective as GRPO; the algorithms differ in how advantages are produced,
    and this class uses PPO-specific loss aggregation.

    Args:
        loss_agg_mode: ``'token-mean'`` averages over every valid response token;
            ``'seq-mean-token-mean'`` averages within each sequence, then across sequences.
    """

    _LOSS_AGG_MODES = {'token-mean', 'seq-mean-token-mean'}

    def __init__(self, loss_agg_mode: Literal['token-mean', 'seq-mean-token-mean'] = 'token-mean', **kwargs):
        super().__init__(**kwargs)
        if loss_agg_mode not in self._LOSS_AGG_MODES:
            raise ValueError(f'Unsupported PPO loss_agg_mode: {loss_agg_mode}. '
                             f'Expected one of {sorted(self._LOSS_AGG_MODES)}.')
        self.loss_agg_mode = loss_agg_mode

    @property
    def supports_streaming(self) -> bool:
        if not super().supports_streaming:
            return False
        if self.loss_agg_mode == 'token-mean' and self._advanced:
            return False
        return True

    @property
    def streaming_unsupported_reason(self) -> str:
        reason = super().streaming_unsupported_reason
        if reason:
            return reason
        if self.loss_agg_mode == 'token-mean' and self._advanced:
            return ('Advanced PPO token-mean controls can change the active-token mask after '
                    'streaming chunks are formed.')
        return ''

    def micro_batch_scale(self, inputs, indices):
        if self.loss_agg_mode != 'token-mean':
            return super().micro_batch_scale(inputs, indices)
        # The configured path scores labels alone; the base path also intersects completion_mask.
        loss_mask_fn = None if self._advanced else self._resolve_loss_mask
        token_counts = [count_loss_tokens(row, self.ignore_index, loss_mask_fn=loss_mask_fn) for row in inputs]
        total_tokens = sum(token_counts)
        return sum(token_counts[index] for index in indices) / total_tokens if total_tokens else 0.0

    def streaming_normalizer(self, inputs):
        if not self.supports_streaming:
            raise NotImplementedError(self.streaming_unsupported_reason)
        if self.loss_agg_mode == 'seq-mean-token-mean':
            return super().streaming_normalizer(inputs)
        loss_mask_fn = None if self._advanced else self._resolve_loss_mask
        units = float(sum(count_loss_tokens(row, self.ignore_index, loss_mask_fn=loss_mask_fn) for row in inputs))
        return units, units

    def _aggregate_loss(
        self,
        per_token_loss: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        **kwargs,
    ) -> 'torch.Tensor':
        if self.loss_agg_mode == 'token-mean':
            return (per_token_loss * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        return super()._aggregate_loss(per_token_loss, loss_mask, **kwargs)


class GSPOLoss(GRPOLoss):
    """GRPO with sequence-level importance sampling (GSPO).

    Alias for ``GRPOLoss(importance_sampling_level='sequence')``; kept as a distinct class
    because the loss registry resolves the ``'gspo'`` name to it.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('importance_sampling_level', 'sequence')
        super().__init__(*args, **kwargs)


class SAPOLoss(GRPOLoss):
    """
    SAPO (Soft-gated Advantage Policy Optimization) Loss.

    Uses soft gating instead of hard clipping.
    """

    def __init__(
        self,
        epsilon: float = 0.2,
        beta: float = 0.0,
        tau_pos: float = 1.0,
        tau_neg: float = 1.0,
        ignore_index: int = -100,
        **kwargs,
    ):
        super().__init__(epsilon=epsilon, beta=beta, ignore_index=ignore_index, **kwargs)
        self.tau_pos = tau_pos
        self.tau_neg = tau_neg

    def _compute_per_token_loss(
        self,
        ratio: 'torch.Tensor',
        advantages: 'torch.Tensor',
        per_token_logps: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """Soft-gated loss."""
        import torch
        gate_pos = torch.sigmoid(self.tau_pos * (ratio - 1)) * (4.0 / self.tau_pos)
        gate_neg = torch.sigmoid(self.tau_neg * (ratio - 1)) * (4.0 / self.tau_neg)
        is_positive = advantages > 0
        soft_gate = torch.where(is_positive, gate_pos, gate_neg)
        return -soft_gate * advantages


class CISPOLoss(GRPOLoss):
    """
    CISPO (Clipped Importance Sampling Policy Optimization) Loss.

    Clamps the IS weight and uses policy gradient.
    """

    def micro_batch_scale(self, inputs, indices):
        token_counts = [
            count_loss_tokens(
                model_input,
                self.ignore_index,
                loss_mask_fn=None if self._advanced else self._resolve_loss_mask,
            ) for model_input in inputs
        ]
        total_tokens = sum(token_counts)
        if total_tokens == 0:
            return 0.0
        return sum(token_counts[index] for index in indices) / total_tokens

    def streaming_normalizer(self, inputs):
        if not self.supports_streaming:
            raise NotImplementedError(self.streaming_unsupported_reason)
        loss_mask_fn = None if self._advanced else self._resolve_loss_mask
        units = float(
            sum(count_loss_tokens(model_input, self.ignore_index, loss_mask_fn=loss_mask_fn) for model_input in inputs))
        return units, units

    def _compute_per_token_loss(
        self,
        ratio: 'torch.Tensor',
        advantages: 'torch.Tensor',
        per_token_logps: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """Clamped ratio * advantage * log_prob.

        The IS weight is truncated from above at ``1 + epsilon_high`` (MiniMax-M1), the same
        bound ``CISPOMetric`` reports as clipped; ``epsilon_high`` defaults to ``epsilon``.
        """
        import torch

        clamped_ratios = torch.clamp(ratio, max=1 + self.epsilon_high).detach()
        return -clamped_ratios * advantages * per_token_logps

    def _aggregate_loss(
        self,
        per_token_loss: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        **kwargs,
    ) -> 'torch.Tensor':
        """Sum over all tokens, divide by total token count."""
        # Use provided num_items_in_batch if available, otherwise use mask sum
        import torch

        num_items = kwargs.get('num_items_in_batch')
        if num_items is None:
            num_items = loss_mask.sum()
        denominator = num_items.clamp(min=1.0) if torch.is_tensor(num_items) else max(float(num_items), 1.0)
        return (per_token_loss * loss_mask).sum() / denominator


class DISLoss(CISPOLoss):
    """DIS (double-sided importance sampling, SAO) Loss.

    Rejection-form sibling of CISPO: a token whose current/rollout ratio leaves the trust
    interval ``(1 - epsilon, 1 + epsilon_high)`` gets ZERO weight instead of being clamped.
    The interval is deliberately wider than PPO's clip; token-level IS only, read without the
    base family's ±5 clamp (rejection is the stability mechanism).

    Args:
        epsilon: Lower trust bound offset; must be in [0, 1).
        epsilon_high: Upper trust bound offset; must be non-negative.
        detach_importance_weight: Stop-gradient through the IS weight (the SAO default); False
            lets gradients flow through the ratio as well.
    """

    def __init__(
        self,
        epsilon: float = 0.3,
        epsilon_high: float = 5.0,
        detach_importance_weight: bool = True,
        **kwargs,
    ):
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f'DIS epsilon must be in [0, 1), got {epsilon}.')
        if epsilon_high < 0.0:
            raise ValueError(f'DIS epsilon_high must be non-negative, got {epsilon_high}.')
        if kwargs.get('importance_sampling_level', 'token') != 'token':
            raise ValueError('DIS is a token-level trust-region objective; importance_sampling_level '
                             'must be "token".')
        super().__init__(epsilon=epsilon, epsilon_high=epsilon_high, **kwargs)
        self.detach_importance_weight = detach_importance_weight

    def _compute_log_importance_weights(self, per_token_logps, per_token_old_logps, loss_mask):
        # No ±5 clamp: it would admit tokens a wider trust bound must reject. ±80 only keeps exp
        # finite (an inf ratio would backprop 0*inf=nan through torch.where and poison the batch).
        return (per_token_logps - per_token_old_logps).clamp(min=-80.0, max=80.0)

    def _compute_per_token_loss(
        self,
        ratio: 'torch.Tensor',
        advantages: 'torch.Tensor',
        per_token_logps: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """Zero-weighted (rejected) outside the trust interval, IS-weighted policy gradient inside."""
        import torch

        trusted = (ratio > 1 - self.epsilon) & (ratio < 1 + self.epsilon_high)
        weight = torch.where(trusted, ratio, torch.zeros_like(ratio))
        if self.detach_importance_weight:
            weight = weight.detach()
        return -weight * advantages * per_token_logps


class BNPOLoss(GRPOLoss):
    """BNPO (Batch-Normalized Policy Optimization) Loss.

    ``token_mean_scope``:
      'micro' (default): per-(micro÷dp)-group token-mean, equal-weighted across groups
        (``num_tokens=0`` => PER-TOKEN-MEAN accumulation).
      'global': return the UN-normalized token sum with ``num_tokens=Σmask`` so the framework
        divides by the GLOBAL token count => strict token-mean, invariant to micro/dp splitting.

    'global' is not the default: token weighting couples response length with advantage,
    while 'micro' localizes the normalization.
    """

    def __init__(self, *args, token_mean_scope: str = 'micro', **kwargs):
        super().__init__(*args, **kwargs)
        assert token_mean_scope in ('global', 'micro'), \
            f'token_mean_scope must be global|micro, got {token_mean_scope!r}'
        self.token_mean_scope = token_mean_scope
        # 'global' returns a token sum (downstream divides by num_tokens=Σmask). Mark it sum-reduction,
        # else LossMetric averages the sums as means and shows a token-count-inflated loss (display only).
        self.reduction = 'sum' if token_mean_scope == 'global' else 'mean'

    def batch_normalizer(self, inputs):
        if self.token_mean_scope != 'global':
            return None
        import torch

        total = 0
        for model_input in inputs:
            labels = torch.as_tensor(model_input['labels']).reshape(1, -1)
            total += int(self._resolve_loss_mask(model_input, labels).sum().item())
        return total

    @property
    def supports_streaming(self) -> bool:
        return self.token_mean_scope == 'global'

    @property
    def streaming_unsupported_reason(self) -> str:
        if self.token_mean_scope == 'global':
            return ''
        return "BNPOLoss(token_mean_scope='micro') equal-weights the configured micro-batches; " \
            "streaming chunk boundaries can change that partition. Use token_mean_scope='global'."

    def streaming_normalizer(self, inputs):
        if self.token_mean_scope != 'global':
            raise NotImplementedError(self.streaming_unsupported_reason)
        units = float(self.batch_normalizer(inputs))
        # The global BNPO objective already returns a token sum.
        return units, 1.0

    def micro_batch_scale(self, inputs, indices):
        """The weight one micro-batch carries, which has to follow ``token_mean_scope``.

        'global' already returns the token SUM with ``num_tokens=Σmask``; scaling here as well
        would divide twice. 'micro' is the equal-weighted mean of per-micro token-means, so the
        inherited sample fraction is its weight; a token fraction would erase the distinction.
        """
        if self.token_mean_scope == 'global':
            return 1.0
        return super().micro_batch_scale(inputs, indices)

    def _aggregate_loss(
        self,
        per_token_loss: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        **kwargs,
    ) -> 'torch.Tensor':
        """global: return the token SUM (the global division is done downstream via
        num_tokens=Σmask). micro (legacy): local token-mean, later equal-weighted across
        micro/dp groups."""
        summed = (per_token_loss * loss_mask).sum()
        if self.token_mean_scope == 'global':
            return summed
        return summed / loss_mask.sum().clamp(min=1.0)

    def _loss_num_tokens(self, loss_mask: 'torch.Tensor'):
        if self.token_mean_scope == 'global':
            return loss_mask.sum().clamp(min=1.0)
        return 0


class DRGRPOLoss(GRPOLoss):
    """
    DR-GRPO (Dynamic Ratio GRPO) Loss.

    Normalizes by batch_size * max_completion_length for consistent gradients.
    """

    def __init__(
        self,
        epsilon: float = 0.2,
        beta: float = 0.0,
        max_completion_length: int = 1024,
        ignore_index: int = -100,
        **kwargs,
    ):
        super().__init__(epsilon=epsilon, beta=beta, ignore_index=ignore_index, **kwargs)
        self.max_completion_length = max_completion_length

    def _aggregate_loss(
        self,
        per_token_loss: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        **kwargs,
    ) -> 'torch.Tensor':
        """Normalize by batch_size * max_completion_length."""
        batch_size = loss_mask.shape[0]
        return (per_token_loss * loss_mask).sum() / (batch_size * self.max_completion_length)

    def streaming_normalizer(self, inputs):
        units = float(len(inputs) * self.max_completion_length)
        return units, units


class REALLoss(GRPOLoss):
    """REAL: a group-level soft-constraint objective (https://arxiv.org/abs/2602.05630).

    Reduces each sequence to its mean token log importance ratio, splits each generation group
    into positive/negative-advantage members and applies a symmetric log-sum-exp soft constraint
    (temperature ``real_tau``). Degenerate groups are skipped; an all-degenerate batch yields a
    zero loss that stays connected to autograd.

    Args:
        real_tau: Softmax temperature scaling the per-group scores (default: 0.5).
        num_generations: Group size; must divide the batch so ``view(-1, num_generations)`` is exact.
    """

    def __init__(self, real_tau: float = 0.5, num_generations: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.real_tau = real_tau
        self.num_generations = num_generations

    @property
    def supports_streaming(self) -> bool:
        return self.beta == 0.0

    @property
    def streaming_unsupported_reason(self) -> str:
        if self.beta == 0.0:
            return ''
        return 'REALLoss with beta > 0 combines a per-group objective and a global token-mean KL term.'

    def streaming_normalizer(self, inputs):
        if not self.supports_streaming:
            raise NotImplementedError(self.streaming_unsupported_reason)
        if self.num_generations <= 0 or len(inputs) % self.num_generations:
            raise ValueError(f'REALLoss requires complete groups, got {len(inputs)} rows for '
                             f'num_generations={self.num_generations}.')
        groups = float(len(inputs) // self.num_generations)
        return groups, groups

    def _reduce_loss(
        self,
        logps: 'torch.Tensor',
        old_logps: 'torch.Tensor',
        ref_logps: Optional['torch.Tensor'],
        advantages: 'torch.Tensor',
        loss_mask: 'torch.Tensor',
        log_importance_weights: 'torch.Tensor',
        outputs: Dict,
        **kwargs,
    ) -> LossOutput:
        import torch
        batch_size = loss_mask.shape[0]
        assert self.num_generations > 0 and batch_size % self.num_generations == 0, (
            f'REAL needs num_generations ({self.num_generations}) to divide the batch ({batch_size}) '
            'into whole groups.')
        mask_sum = loss_mask.sum(-1).clamp(min=1.0)

        # Per-sequence score = mean token log importance ratio, recomputed UNCLAMPED from
        # logps/old_logps (not the base class's clamped weights) to match legacy element-wise.
        log_ratio = logps - old_logps
        global_scores = (log_ratio * loss_mask).sum(-1) / mask_sum
        # advantages is per-token [B, T] (constant across tokens without a teacher); reduce to a scalar.
        seq_advantages = (advantages * loss_mask).sum(-1) / mask_sum

        group_scores = global_scores.view(-1, self.num_generations)
        group_rewards = seq_advantages.view(-1, self.num_generations)

        pos_mask = group_rewards > 0
        neg_mask = group_rewards <= 0
        valid_mask = (pos_mask.sum(dim=1) != 0) & (neg_mask.sum(dim=1) != 0)

        if not bool(valid_mask.any()):
            loss = global_scores.mean() * 0.0
        else:
            batch_scores = group_scores[valid_mask]
            batch_pos_mask = pos_mask[valid_mask]
            batch_neg_mask = neg_mask[valid_mask]

            scaled_scores = batch_scores / self.real_tau
            zeros = torch.zeros(batch_scores.size(0), 1, device=batch_scores.device, dtype=batch_scores.dtype)

            # Negative loss: log(1 + sum(exp(S_neg)))
            neg_input = scaled_scores.masked_fill(~batch_neg_mask, float('-inf'))
            neg_loss = torch.logsumexp(torch.cat([neg_input, zeros], dim=1), dim=1)
            # Positive loss: log(1 + sum(exp(-S_pos)))
            pos_input = (-scaled_scores).masked_fill(~batch_pos_mask, float('-inf'))
            pos_loss = torch.logsumexp(torch.cat([pos_input, zeros], dim=1), dim=1)

            loss = (neg_loss + pos_loss).sum() / group_rewards.size(0)

        # REAL's KL is a standalone global token-mean term (legacy grpo_trainer.py:1137-1139), not the
        # per-token penalty the base surrogate folds into per_token_loss.
        if self.beta != 0.0 and ref_logps is not None:
            per_token_kl = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1
            kl_loss = (per_token_kl * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
            loss = loss + self.beta * kl_loss

        return LossOutput(loss=loss, num_tokens=self._loss_num_tokens(loss_mask))

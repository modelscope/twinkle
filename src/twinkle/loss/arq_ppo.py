# Copyright (c) ModelScope Contributors. All rights reserved.
"""Joint policy/V/Q loss for Autoregressive Q PPO."""

from __future__ import annotations
from typing import Any, Optional

import numpy as np

from twinkle.arq import build_turn_layout, readout_turn_values, selected_log_probs
from twinkle.data_format import LossOutput
from twinkle.loss.base import Loss


def _per_sample_rows(value: Any, batch_size: int, name: str) -> list[list[float]]:
    """Normalize a sample-aligned ragged lane to Python numeric rows."""
    import torch

    if value is None:
        raise ValueError(f"ARQPPOLoss requires {name}")
    if isinstance(value, torch.Tensor):
        if value.ndim == 1 and batch_size == 1:
            value = value.unsqueeze(0)
        if value.ndim < 2 or value.shape[0] != batch_size:
            raise ValueError(f"{name} must have one row per sample, got {tuple(value.shape)}")
        value = [row.detach().cpu().tolist() for row in value]
    elif isinstance(value, np.ndarray):
        value = _per_sample_rows(torch.as_tensor(value), batch_size, name)
    elif isinstance(value, (list, tuple)):
        if len(value) != batch_size:
            raise ValueError(f"{name} carries {len(value)} rows for {batch_size} samples")
        value = [list(row) if isinstance(row, (list, tuple, np.ndarray)) else [row] for row in value]
    else:
        raise TypeError(f"{name} must be a tensor, array, or sequence, got {type(value).__name__}")
    return [[float(item) for item in row] for row in value]


def _turn_value_rows(value: Any, batch_size: int, name: str) -> list[list[float]]:
    return _per_sample_rows(value, batch_size, name)


def _turn_tensor_rows(value: Any, batch_size: int, name: str) -> list[Any]:
    """Keep current V/Q as tensors so their readout branch stays differentiable."""
    import torch

    if value is None:
        raise ValueError(f"ARQPPOLoss requires {name}")
    if isinstance(value, torch.Tensor):
        if value.ndim == 1 and batch_size == 1:
            value = value.unsqueeze(0)
        if value.ndim < 2 or value.shape[0] != batch_size:
            raise ValueError(f"{name} must have one row per sample, got {tuple(value.shape)}")
        return [row.reshape(-1) for row in value]
    if isinstance(value, (list, tuple)):
        if len(value) != batch_size:
            raise ValueError(f"{name} carries {len(value)} rows for {batch_size} samples")
        rows = []
        for row in value:
            rows.append(torch.as_tensor(row).reshape(-1) if not isinstance(row, torch.Tensor) else row.reshape(-1))
        return rows
    raise TypeError(f"{name} must be a tensor or sequence, got {type(value).__name__}")


class ARQPPOLoss(Loss):
    """Single-rollout PPO with shared-LM-head turn-level V/Q heads.

    The LM produces ordinary policy logits and two reserved value-token
    logits.  This loss combines:

    * clipped PPO on ordinary policy tokens;
    * clipped regression of bounded turn-level ``V(s_t)``;
    * clipped regression of bounded turn-level ``Q(s_t, a_t)``;
    * optional reference-policy KL and entropy terms.
    """

    require_logits = True
    require_logps = False
    require_values = False
    require_entropy = False
    fused_lm_head = True
    require_arq_values = True

    def __init__(
        self,
        positive_token_id: int,
        negative_token_id: int,
        *,
        epsilon: float = 0.2,
        epsilon_high: float | None = None,
        beta: float = 0.0,
        entropy_coef: float = 0.0,
        cliprange_value: float = 0.2,
        vf_coef: float = 1.0,
        q_loss_coef: float = 1.0,
        value_temperature: float = 1.0,
        reward_max: float = 1.0,
        logprob_chunk_size: int = 128,
    ):
        if int(positive_token_id) == int(negative_token_id):
            raise ValueError("ARQ positive and negative token ids must differ")
        if epsilon < 0 or (epsilon_high is not None and epsilon_high < 0):
            raise ValueError("ARQ PPO clip ranges must be non-negative")
        if beta < 0 or entropy_coef < 0:
            raise ValueError("ARQ KL and entropy coefficients must be non-negative")
        if cliprange_value < 0 or vf_coef < 0 or q_loss_coef < 0:
            raise ValueError("ARQ value clip/loss coefficients must be non-negative")
        if value_temperature <= 0 or reward_max <= 0:
            raise ValueError("ARQ value_temperature and reward_max must be positive")
        if logprob_chunk_size < 1:
            raise ValueError("ARQ logprob_chunk_size must be positive")

        self.positive_token_id = int(positive_token_id)
        self.negative_token_id = int(negative_token_id)
        self.epsilon = float(epsilon)
        self.epsilon_high = float(epsilon if epsilon_high is None else epsilon_high)
        self.beta = float(beta)
        self.entropy_coef = float(entropy_coef)
        self.cliprange_value = float(cliprange_value)
        self.vf_coef = float(vf_coef)
        self.q_loss_coef = float(q_loss_coef)
        self.value_temperature = float(value_temperature)
        self.reward_max = float(reward_max)
        self.logprob_chunk_size = int(logprob_chunk_size)
        self.require_entropy = self.entropy_coef > 0.0

    def micro_batch_scale(self, inputs, indices):
        return len(indices) / len(inputs) if inputs else 0.0

    @staticmethod
    def _clipped_regression(current, old, target, cliprange):
        import torch

        clipped = old + torch.clamp(current - old, -cliprange, cliprange)
        raw = (current - target).square()
        bounded = (clipped - target).square()
        return 0.5 * torch.maximum(raw, bounded)

    def __call__(self, inputs, outputs, **kwargs) -> LossOutput:
        import torch

        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")
        if labels is None or input_ids is None:
            raise ValueError("ARQPPOLoss requires input_ids and labels")
        if inputs.get("_sequence_layout") is not None:
            raise ValueError(
                "ARQPPOLoss requires padded turn boundaries; padding-free and "
                "sequence/context parallel layouts are not supported"
            )
        labels = torch.as_tensor(labels)
        input_ids = torch.as_tensor(input_ids)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
            input_ids = input_ids.unsqueeze(0)
        completion_mask = inputs.get("completion_mask")
        if completion_mask is not None:
            completion_mask = torch.as_tensor(completion_mask)
            if completion_mask.ndim == 1:
                completion_mask = completion_mask.unsqueeze(0)

        hidden = outputs.get("logits")
        lm_head = outputs.get("lm_head")
        if hidden is None or lm_head is None:
            raise ValueError('ARQPPOLoss needs fused hidden states and outputs["lm_head"]')
        batch_size = labels.shape[0]
        if hidden.ndim != 3 or hidden.shape[:2] != labels.shape:
            raise ValueError(f"ARQ hidden/labels disagree: hidden={tuple(hidden.shape)} labels={tuple(labels.shape)}")

        layouts = []
        turn_counts = []
        for row in range(batch_size):
            layout = build_turn_layout(
                {
                    "input_ids": input_ids[row].detach().cpu().tolist(),
                    "labels": labels[row].detach().cpu().tolist(),
                    "completion_mask": (
                        completion_mask[row].detach().cpu().tolist() if completion_mask is not None else None
                    ),
                }
            )
            layouts.append(layout)
            turn_counts.append(layout.num_turns)

        response_lengths = [len(layout.policy_positions) for layout in layouts]
        old_logps = kwargs.get("old_logps")
        if old_logps is None:
            old_logps = kwargs.get("rollout_logps")
        old_rows = _per_sample_rows(old_logps, batch_size, "old_logps")
        advantage_rows = _per_sample_rows(kwargs.get("advantages"), batch_size, "advantages")
        for row, expected in enumerate(response_lengths):
            if len(old_rows[row]) != expected or len(advantage_rows[row]) != expected:
                raise ValueError(
                    f"ARQ row {row} has {expected} policy tokens but old_logps/advantages carry "
                    f"{len(old_rows[row])}/{len(advantage_rows[row])}"
                )

        row_indices: list[int] = []
        positions: list[int] = []
        targets: list[int] = []
        for row, layout in enumerate(layouts):
            row_indices.extend([row] * len(layout.policy_positions))
            positions.extend(layout.policy_positions)
            targets.extend(layout.target_token_ids)
        temperature = float(kwargs.get("temperature", 1.0))
        current_logps, entropies = selected_log_probs(
            hidden,
            row_indices,
            positions,
            targets,
            lm_head,
            excluded_token_ids=self.value_token_ids,
            chunk_size=self.logprob_chunk_size,
            temperature=temperature,
            return_entropy=self.entropy_coef > 0.0,
        )

        cursor = 0
        policy_terms = []
        entropy_terms = []
        kl_terms = []
        ref_rows = _per_sample_rows(kwargs.get("ref_logps"), batch_size, "ref_logps") if self.beta != 0.0 else None
        for row, length in enumerate(response_lengths):
            current = current_logps[cursor : cursor + length]
            old = torch.as_tensor(old_rows[row], dtype=current.dtype, device=current.device)
            advantage = torch.as_tensor(advantage_rows[row], dtype=current.dtype, device=current.device)
            log_ratio = torch.clamp(current - old, min=-20.0, max=20.0)
            ratio = log_ratio.exp()
            clipped_ratio = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon_high)
            policy_terms.append(-torch.minimum(ratio * advantage, clipped_ratio * advantage).mean())
            if entropies is not None:
                entropy_terms.append(entropies[cursor : cursor + length].mean())
            if ref_rows is not None:
                ref = torch.as_tensor(ref_rows[row], dtype=current.dtype, device=current.device)
                if ref.numel() != length:
                    raise ValueError(f"ARQ ref_logps row {row} has {ref.numel()} values, expected {length}")
                delta = torch.clamp(ref - current, max=20.0)
                kl_terms.append((delta.exp() - delta - 1.0).mean())
            cursor += length

        policy_loss = torch.stack(policy_terms).mean()
        if entropy_terms:
            policy_loss = policy_loss - self.entropy_coef * torch.stack(entropy_terms).mean()
        if kl_terms:
            policy_loss = policy_loss + self.beta * torch.stack(kl_terms).mean()

        current_v_rows = outputs.get("arq_v_values")
        current_q_rows = outputs.get("arq_q_values")
        if current_v_rows is None or current_q_rows is None:
            readout = readout_turn_values(
                input_ids=input_ids,
                labels=labels,
                completion_mask=completion_mask,
                hidden_states=hidden,
                lm_head=lm_head,
                config=self._arq_config(),
            )
            current_v_rows = readout["arq_v_values"]
            current_q_rows = readout["arq_q_values"]
        current_v = _turn_tensor_rows(current_v_rows, batch_size, "arq_v_values")
        current_q = _turn_tensor_rows(current_q_rows, batch_size, "arq_q_values")

        value_loss = policy_loss.new_zeros(())
        q_loss = policy_loss.new_zeros(())
        if self.vf_coef != 0.0:
            old_v = _turn_value_rows(kwargs.get("arq_old_v_values"), batch_size, "arq_old_v_values")
            targets_v = _turn_value_rows(kwargs.get("arq_v_targets"), batch_size, "arq_v_targets")
            losses = []
            for row, count in enumerate(turn_counts):
                if len(current_v[row]) != count or len(old_v[row]) != count or len(targets_v[row]) != count:
                    raise ValueError(
                        f"ARQ V row {row} has {count} turns but current/old/target carry "
                        f"{len(current_v[row])}/{len(old_v[row])}/{len(targets_v[row])}"
                    )
                current = current_v[row].to(device=policy_loss.device, dtype=policy_loss.dtype)
                old = torch.as_tensor(old_v[row], dtype=policy_loss.dtype, device=policy_loss.device)
                target = torch.as_tensor(targets_v[row], dtype=policy_loss.dtype, device=policy_loss.device)
                losses.append(self._clipped_regression(current, old, target, self.cliprange_value).mean())
            value_loss = torch.stack(losses).mean()

        if self.q_loss_coef != 0.0:
            old_q = _turn_value_rows(kwargs.get("arq_old_q_values"), batch_size, "arq_old_q_values")
            targets_q = _turn_value_rows(kwargs.get("arq_q_targets"), batch_size, "arq_q_targets")
            losses = []
            for row, count in enumerate(turn_counts):
                if len(current_q[row]) != count or len(old_q[row]) != count or len(targets_q[row]) != count:
                    raise ValueError(
                        f"ARQ Q row {row} has {count} turns but current/old/target carry "
                        f"{len(current_q[row])}/{len(old_q[row])}/{len(targets_q[row])}"
                    )
                current = current_q[row].to(device=policy_loss.device, dtype=policy_loss.dtype)
                old = torch.as_tensor(old_q[row], dtype=policy_loss.dtype, device=policy_loss.device)
                target = torch.as_tensor(targets_q[row], dtype=policy_loss.dtype, device=policy_loss.device)
                losses.append(self._clipped_regression(current, old, target, self.cliprange_value).mean())
            q_loss = torch.stack(losses).mean()

        total = policy_loss + self.vf_coef * value_loss + self.q_loss_coef * q_loss
        return LossOutput(
            loss=total,
            num_tokens=0,
            channel_loss={
                "policy": torch.stack((policy_loss.detach(), policy_loss.new_tensor(1.0))),
                "v": torch.stack(((self.vf_coef * value_loss).detach(), policy_loss.new_tensor(1.0))),
                "q": torch.stack(((self.q_loss_coef * q_loss).detach(), policy_loss.new_tensor(1.0))),
            },
        )

    @property
    def value_token_ids(self) -> tuple[int, int]:
        return self.positive_token_id, self.negative_token_id

    def _arq_config(self):
        from twinkle.arq import ARQConfig

        return ARQConfig(
            positive_token_id=self.positive_token_id,
            negative_token_id=self.negative_token_id,
            value_temperature=self.value_temperature,
            reward_max=self.reward_max,
        )


AutoregressiveQPPOLoss = ARQPPOLoss

__all__ = ["ARQPPOLoss", "AutoregressiveQPPOLoss"]

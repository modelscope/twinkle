# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared reward-shaping helpers; callers must fold rewards identically to the estimators."""
import torch
from typing import Optional, Sequence, Union


def subtract_group_baseline(grouped: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
    """Subtract the baseline without leaving roundoff in groups of equal scored rewards."""
    missing = grouped.isnan()
    low = grouped.masked_fill(missing, float('inf')).amin(dim=1, keepdim=True)
    high = grouped.masked_fill(missing, -float('inf')).amax(dim=1, keepdim=True)
    # Keep unscored rows as NaN until batch normalization is complete.
    return grouped - torch.where(low == high, grouped, baseline)


def nanstd(tensor: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False) -> torch.Tensor:
    """Standard deviation ignoring NaNs, Bessel-corrected (NaN where fewer than 2 valid entries)."""
    mean = torch.nanmean(tensor, dim=dim, keepdim=True)
    variance = torch.nanmean((tensor - mean)**2, dim=dim, keepdim=True)
    count = torch.sum(~torch.isnan(tensor), dim=dim, keepdim=True)
    correction = count / (count - 1)
    correction = torch.where(count > 1, correction, torch.full_like(correction, float('nan')))
    variance = variance * correction  # Bessel's correction
    std = torch.sqrt(variance)
    if not keepdim and dim is not None:
        std = std.squeeze(dim)
    return std


def reduce_rewards(rewards: torch.Tensor, reward_weights: Optional[Sequence[float]]) -> torch.Tensor:
    """Collapse a ``[N, n_funcs]`` per-function reward matrix to ``[N]``.

    NaN entries drop out; no weights means equal weights and must fold identically to explicit
    equal weights. An all-NaN row stays NaN (never scored, must not become a fake 0).
    """
    if rewards.dim() <= 1:
        return rewards
    if reward_weights is None:
        folded = rewards.nansum(dim=-1)
    else:
        weights = torch.as_tensor(reward_weights, dtype=rewards.dtype, device=rewards.device)
        folded = (rewards * weights.unsqueeze(0)).nansum(dim=1)
    return folded.masked_fill(torch.isnan(rewards).all(dim=-1), float('nan'))


def apply_kl_in_reward(
    rewards: torch.Tensor,
    *,
    kl_in_reward: bool = False,
    beta: float = 0.0,
    kl_values: Optional[Union[torch.Tensor, Sequence[float]]] = None,
) -> torch.Tensor:
    """Subtract ``beta * kl_values`` from rewards BEFORE normalization (ref-model regularization)."""
    if kl_in_reward and beta != 0.0 and kl_values is not None:
        if not torch.is_tensor(kl_values):
            kl_values = torch.as_tensor(kl_values, dtype=rewards.dtype, device=rewards.device)
        rewards = rewards - beta * kl_values
    return rewards


def compute_gdpo_advantages(
    rewards_per_func: torch.Tensor,
    reward_weights: Optional[Sequence[float]],
    num_generations: int,
) -> torch.Tensor:
    """GDPO advantages: per-function group Z-score, weighted sum, then a batch Z-score.

    Needs the full ``[N, n_funcs]`` matrix rather than the summed reward.
    """
    K = num_generations
    n_funcs = rewards_per_func.shape[1]
    if reward_weights is None:
        weights = torch.ones(n_funcs, dtype=rewards_per_func.dtype, device=rewards_per_func.device)
    else:
        weights = torch.as_tensor(reward_weights, dtype=rewards_per_func.dtype, device=rewards_per_func.device)
    normalized = []
    for i in range(n_funcs):
        r_i = rewards_per_func[:, i].view(-1, K)
        g_mean = torch.nanmean(r_i, dim=1, keepdim=True)
        g_std = nanstd(r_i, dim=1, keepdim=True) + 1e-8
        centered = subtract_group_baseline(r_i, g_mean)
        norm_i = torch.nan_to_num(centered / g_std, nan=0.0)
        normalized.append(weights[i] * norm_i.view(-1))
    summed = sum(normalized)
    return (summed - summed.mean()) / (summed.std() + 1e-8)

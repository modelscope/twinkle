# Copyright (c) ModelScope Contributors. All rights reserved.
# This matches verl's ``reinforce_plus_plus_baseline``
from typing import TYPE_CHECKING, List, Literal, Union

from twinkle import remote_class, remote_function
from ._utils import apply_kl_in_reward, nanstd, reduce_rewards, subtract_group_baseline
from .base import Advantage

if TYPE_CHECKING:
    import torch


@remote_class(execute='first')
class ReinforcePPBaselineAdvantage(Advantage):
    """Reinforce++-baseline advantage estimator (https://arxiv.org/abs/2501.03262).

    After group-mean subtraction, applies global whitening. The epsilon must live INSIDE the
    square root of the Bessel-corrected variance -- ``(x - mean) * rsqrt(var_unbiased + 1e-8)``,
    not ``x / (std + eps)``.

    Formula:
        centered_i = score_i - group_mean_i
        advantages = (centered - mean(centered)) * rsqrt(var_unbiased(centered) + 1e-8)
    """

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, ))
    def __call__(self, trajs, **kwargs):
        """Trajectories and forward lanes in, training-target columns out -- see :class:`Advantage`."""
        return self._call(trajs, **kwargs)

    def _per_sequence(self,
                      rewards: Union['torch.Tensor', List[float]],
                      num_generations: int = 1,
                      scale: Literal['group', 'batch', 'none'] = 'batch',
                      **kwargs) -> 'torch.Tensor':
        """Compute Reinforce++-baseline advantages.

        Args:
            rewards: ``[N]`` scalar rewards (or ``[N, n_funcs]`` matrix).
            num_generations: Group size K.
            scale: ``'batch'`` (default) applies global whitening; ``'none'`` skips it.
            **kwargs:
                reward_weights: Optional weights for multi-function reward reduction.
                kl_in_reward / beta / kl_values: Optional ref-model KL regularization.

        Returns:
            advantages: Tensor of shape ``[N]``.
        """
        import torch
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor(rewards, dtype=torch.float32)

        rewards = reduce_rewards(rewards, kwargs.get('reward_weights'))
        # A never-scored row stays NaN through the KL fold and out of the group mean and whitening
        # statistics; imputing 0 would shift every scored row and fabricate a signal for it.
        rewards = apply_kl_in_reward(
            rewards,
            kl_in_reward=kwargs.get('kl_in_reward', False),
            beta=kwargs.get('beta', 0.0),
            kl_values=kwargs.get('kl_values'),
        )

        if num_generations <= 0 or rewards.numel() % num_generations != 0:
            raise ValueError(
                f'rewards numel ({rewards.numel()}) must be divisible by num_generations ({num_generations})')

        K = num_generations

        # Group-mean subtraction (verl uses a zero baseline for a size-1 group; K>=2 is the real GRPO case)
        if K > 1:
            grouped = rewards.view(-1, K)
            group_mean = grouped.nanmean(dim=1, keepdim=True)
            centered = subtract_group_baseline(grouped, group_mean).view(-1)
        else:
            centered = rewards.clone()

        # Global whitening: verl's masked_whiten = (x - mean) * rsqrt(var_unbiased + 1e-8)
        if scale == 'batch' and centered.numel() > 1:
            mean = torch.nanmean(centered)
            var = nanstd(centered)**2
            centered = (centered - mean) * torch.rsqrt(var + 1e-8)

        return torch.nan_to_num(centered, nan=0.0).view(-1)

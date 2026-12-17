# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import TYPE_CHECKING, List, Literal, Union

from twinkle import remote_class, remote_function
from ._utils import apply_kl_in_reward, compute_gdpo_advantages, constant_reward_groups, nanstd, reduce_rewards
from .base import Advantage

if TYPE_CHECKING:
    import torch


@remote_class(execute='first')
class GRPOAdvantage(Advantage):

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, ))
    def __call__(self, trajs, **kwargs):
        """Trajectories and forward lanes in, training-target columns out -- see :class:`Advantage`."""
        return self._call(trajs, **kwargs)

    def _per_sequence(self,
                      rewards: Union['torch.Tensor', List[float]],
                      num_generations: int = 1,
                      scale: Literal['group', 'batch', 'none', 'gdpo'] = 'group',
                      **kwargs) -> 'torch.Tensor':
        """
            GRPO-style advantages: subtract group mean.

            For each group of samples from the same prompt:
                advantage_i = reward_i - mean(rewards_in_group)

            Args:
                rewards: Reward values, shape [batch_size] or list of floats.
                num_generations: Number of samples per prompt.
                scale: How to normalize advantages
                    - 'group': Divide by group std
                    - 'batch': Divide by batch std
                    - 'none': No normalization

            Returns:
                advantages: Tensor of shape [batch_size]
        """
        import torch
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor(rewards, dtype=torch.float32)

        if scale == 'gdpo':
            # Per-function group-normalize -> weighted-sum -> batch-normalize. Needs the 2D
            # [N, n_funcs] matrix + weights, so it runs before the reward reduction below.
            if rewards.dim() <= 1:
                raise ValueError("scale='gdpo' requires a 2D [N, n_funcs] per-function reward matrix.")
            return compute_gdpo_advantages(rewards, kwargs.get('reward_weights'), num_generations)

        # reduce_rewards folds NaN-aware (no weights means equal weights); apply_kl_in_reward is a
        # no-op unless kl_in_reward is requested.
        rewards = reduce_rewards(rewards, kwargs.get('reward_weights'))
        rewards = apply_kl_in_reward(
            rewards,
            kl_in_reward=kwargs.get('kl_in_reward', False),
            beta=kwargs.get('beta', 0.0),
            kl_values=kwargs.get('kl_values'),
        )

        if num_generations <= 0 or rewards.numel() % num_generations != 0:
            raise ValueError('Invalid')

        if num_generations == 1:
            # One sample per group: the advantage is identically zero. Warn, do NOT fall back to
            # batch-centered or raw rewards (no scale below re-centers).
            import warnings

            warnings.warn('num_generations == 1: GRPO group-relative advantages are identically zero. '
                          'Raise num_generations for a meaningful group baseline.')
            return torch.zeros_like(rewards)

        grouped = rewards.view(-1, num_generations)
        # Unscored rows ride as NaN: nanmean/nanstd keep them out of the group statistics and
        # nan_to_num lands them at a zero advantage.
        group_mean = torch.nanmean(grouped, dim=1, keepdim=True)
        advantages = (grouped - group_mean).masked_fill(constant_reward_groups(grouped), 0.0)

        if scale == 'group':
            group_std = nanstd(grouped, dim=1, keepdim=True)
            advantages = advantages / (group_std + 1e-8)
        elif scale == 'batch':
            batch_std = nanstd(grouped)
            advantages = advantages / (batch_std + 1e-8)

        return torch.nan_to_num(advantages, nan=0.0).view(-1)

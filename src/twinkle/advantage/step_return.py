# Copyright (c) ModelScope Contributors. All rights reserved.
"""Per-turn return credit assignment for multi-turn rollouts."""
from numbers import Real
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Union

from .base import Advantage
from .grpo import GRPOAdvantage

if TYPE_CHECKING:
    import torch


class StepReturnAdvantage(Advantage):
    """Compute per-turn discounted returns and expand them to policy tokens.

    The component is intentionally independent from rollout and data-transfer
    implementations. Callers provide one step-reward row and one trainable-token
    count row per episode. The per-turn result is then normalized with the same
    ``group``, ``batch``, and ``none`` scale semantics as :class:`GRPOAdvantage`.

    Args:
        gamma: Discount factor in ``(0, 1]``.
    """

    def __init__(self, gamma: float = 1.0):
        self.gamma = _validate_gamma(gamma)
        self._grpo = GRPOAdvantage()

    def per_turn_returns(
        self,
        step_rewards: Sequence[Sequence[float]],
        terminal_reward: Union[float, Sequence[float]] = 0.0,
        *,
        gamma: Optional[float] = None,
        terminal: bool = True,
    ) -> List[List[float]]:
        """Return ``G_k`` for every turn of every episode.

        ``G_k = sum_{j >= k} gamma ** (j - k) * r_j
        + gamma ** (T - k) * R``, where ``r_j`` is a step reward, ``R`` is an
        optional terminal reward, and ``T`` is the episode's turn count.
        """
        gamma_value = self.gamma if gamma is None else _validate_gamma(gamma)
        if isinstance(terminal_reward, Real):
            terminal_rewards = [float(terminal_reward)] * len(step_rewards)
        else:
            terminal_rewards = [float(value) for value in terminal_reward]
            if len(terminal_rewards) != len(step_rewards):
                raise ValueError(f'expected {len(step_rewards)} terminal rewards, '
                                 f'got {len(terminal_rewards)}')

        returns_by_episode: List[List[float]] = []
        for rewards, final_reward in zip(step_rewards, terminal_rewards):
            rewards = [float(value) for value in rewards]
            returns = [0.0] * len(rewards)
            tail = float(final_reward) if terminal else 0.0
            for index in range(len(rewards) - 1, -1, -1):
                tail = rewards[index] + gamma_value * tail
                returns[index] = tail
            returns_by_episode.append(returns)
        return returns_by_episode

    def __call__(
        self,
        rewards: Union['torch.Tensor', List[float]],
        num_generations: int = 1,
        scale: Literal['group', 'batch', 'none'] = 'group',
        *,
        step_rewards: Optional[Sequence[Sequence[float]]] = None,
        gamma: Optional[float] = None,
        **kwargs,
    ) -> 'torch.Tensor':
        """Return one scalar advantage per episode.

        Without ``step_rewards`` this delegates directly to
        :class:`GRPOAdvantage`. With step rewards, the first-turn return ``G_0``
        replaces the episode reward before applying the same normalization.
        """
        if step_rewards is None:
            return self._grpo(rewards, num_generations=num_generations, scale=scale)

        terminal_rewards = _terminal_reward_values(rewards, len(step_rewards))
        returns = self.per_turn_returns(step_rewards, terminal_rewards, gamma=gamma)
        effective_rewards = [row[0] if row else terminal_rewards[index] for index, row in enumerate(returns)]
        return self._grpo(effective_rewards, num_generations=num_generations, scale=scale)

    def token_advantages(
        self,
        step_rewards: Sequence[Sequence[float]],
        turn_token_counts: Sequence[Sequence[int]],
        *,
        rewards: Optional[Union['torch.Tensor', List[float]]] = None,
        num_generations: int = 1,
        scale: Literal['group', 'batch', 'none'] = 'group',
        gamma: Optional[float] = None,
    ) -> List[List[float]]:
        """Return one advantage per trainable token, grouped by episode.

        Each turn is centered and scaled independently over the episodes in the
        relevant group that reached that turn. Episodes with different lengths
        therefore produce ragged rows rather than requiring padding.

        If every step reward is zero, this method delegates the scalar
        computation to :class:`GRPOAdvantage` and broadcasts its result over each
        episode's trainable tokens. This is the strict backwards-compatible path,
        including benchmark batches with uneven turn counts.
        """
        _validate_scale(scale)
        _validate_turn_counts(step_rewards, turn_token_counts)
        terminal_rewards = _terminal_reward_values(rewards, len(step_rewards))
        if not step_rewards:
            return []

        gamma_value = self.gamma if gamma is None else _validate_gamma(gamma)
        if all(float(value) == 0.0 for row in step_rewards for value in row):
            scalar = self._grpo(terminal_rewards, num_generations=num_generations, scale=scale).tolist()
            return [[float(scalar[index])] * sum(counts) for index, counts in enumerate(turn_token_counts)]

        returns = self.per_turn_returns(step_rewards, terminal_rewards, gamma=gamma_value)
        baselines, divisors = self._per_turn_stats(returns, num_generations, scale)
        token_rows: List[List[float]] = []
        for episode_index, (episode_returns, counts) in enumerate(zip(returns, turn_token_counts)):
            row: List[float] = []
            for turn_index, (value, count) in enumerate(zip(episode_returns, counts)):
                advantage = ((float(value) - baselines[episode_index][turn_index])
                             / divisors[episode_index][turn_index])
                row.extend([advantage] * count)
            token_rows.append(row)
        return token_rows

    def from_trajectories(
        self,
        trajectories: Sequence[dict],
        num_generations: int = 1,
        scale: Literal['group', 'batch', 'none'] = 'group',
        gamma: Optional[float] = None,
    ) -> List[List[float]]:
        """Read verified step-credit fields from trajectory dictionaries.

        Every trajectory must carry ``step_credit_valid=True`` together with
        ``step_rewards`` and ``turn_token_counts``. A missing or false validity
        marker is rejected rather than interpreted as valid.
        """
        terminal_rewards: List[float] = []
        step_rewards: List[List[float]] = []
        turn_token_counts: List[List[int]] = []
        for episode_index, trajectory in enumerate(trajectories):
            if trajectory.get('step_credit_valid') is not True:
                raise ValueError(f'episode {episode_index} has no verified step-credit data')
            if trajectory.get('step_rewards') is None:
                raise ValueError(f'episode {episode_index} is missing step_rewards')
            if trajectory.get('turn_token_counts') is None:
                raise ValueError(f'episode {episode_index} is missing turn_token_counts')

            terminal_rewards.append(_trajectory_reward(trajectory))
            step_rewards.append([float(value) for value in trajectory['step_rewards']])
            turn_token_counts.append([
                _validated_token_count(value, episode_index, turn_index)
                for turn_index, value in enumerate(trajectory['turn_token_counts'])
            ])

        return self.token_advantages(
            step_rewards,
            turn_token_counts,
            rewards=terminal_rewards,
            num_generations=num_generations,
            scale=scale,
            gamma=gamma,
        )

    @staticmethod
    def _per_turn_stats(
        per_episode_returns: List[List[float]],
        num_generations: int,
        scale: str,
    ) -> tuple[List[List[float]], List[List[float]]]:
        """Return per-episode baselines and divisors for each turn column."""
        import torch

        batch_size = len(per_episode_returns)
        if num_generations <= 0 or batch_size % num_generations != 0:
            raise ValueError('Invalid num_generations')

        baselines = [[0.0] * len(row) for row in per_episode_returns]
        divisors = [[1.0] * len(row) for row in per_episode_returns]

        def column(scope: int, turn: int) -> List[float]:
            if scope < 0:
                members = range(batch_size)
            else:
                members = range(scope * num_generations, (scope + 1) * num_generations)
            return [per_episode_returns[index][turn] for index in members if len(per_episode_returns[index]) > turn]

        def stats(scope: int, turn: int) -> tuple[float, float]:
            if num_generations == 1 and scale == 'group':
                return 0.0, 1.0

            values = column(scope, turn)
            mean = float(torch.tensor(values, dtype=torch.float32).mean())
            if scale == 'none':
                return mean, 1.0

            spread = values if scale == 'group' else column(-1, turn)
            if len(spread) < 2:
                return mean, 1.0
            std = float(torch.tensor(spread, dtype=torch.float32).std())
            return mean, std + 1e-8

        cache = {}
        for episode_index, returns in enumerate(per_episode_returns):
            scope = episode_index // num_generations if num_generations > 1 else -1
            for turn_index in range(len(returns)):
                key = (scope, turn_index)
                if key not in cache:
                    cache[key] = stats(scope, turn_index)
                baselines[episode_index][turn_index], divisors[episode_index][turn_index] = cache[key]
        return baselines, divisors


def _validate_gamma(gamma: float) -> float:
    value = float(gamma)
    if not 0.0 < value <= 1.0:
        raise ValueError(f'gamma must be in (0, 1], got {value}')
    return value


def _validate_scale(scale: str) -> None:
    if scale not in {'group', 'batch', 'none'}:
        raise ValueError(f"scale must be 'group', 'batch', or 'none', got {scale!r}")


def _validate_turn_counts(
    step_rewards: Sequence[Sequence[float]],
    turn_token_counts: Sequence[Sequence[int]],
) -> None:
    if len(step_rewards) != len(turn_token_counts):
        raise ValueError(f'step_rewards has {len(step_rewards)} episodes but '
                         f'turn_token_counts has {len(turn_token_counts)}')
    for episode_index, (rewards, counts) in enumerate(zip(step_rewards, turn_token_counts)):
        if len(rewards) != len(counts):
            raise ValueError(f'episode {episode_index} has {len(rewards)} turns but {len(counts)} token counts')
        for turn_index, count in enumerate(counts):
            _validated_token_count(count, episode_index, turn_index)


def _validated_token_count(value, episode_index: int, turn_index: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f'invalid token count {value!r} at episode {episode_index}, turn {turn_index}')
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid token count {value!r} at episode {episode_index}, turn {turn_index}') from exc
    if count < 0 or count != value:
        raise ValueError(f'invalid token count {value!r} at episode {episode_index}, turn {turn_index}')
    return count


def _terminal_reward_values(rewards, expected_size: int) -> List[float]:
    """Match GRPO's reward contract, including summing reward components."""
    import torch

    if rewards is None:
        return [0.0] * expected_size
    if not isinstance(rewards, torch.Tensor):
        rewards = torch.tensor(rewards, dtype=torch.float32)
    if rewards.dim() > 1:
        rewards = rewards.sum(dim=-1)
    values = [float(value) for value in rewards.flatten().tolist()]
    if len(values) != expected_size:
        raise ValueError(f'expected {expected_size} terminal rewards, got {len(values)}')
    return values


def _trajectory_reward(trajectory: dict) -> float:
    reward = trajectory.get('rewards')
    if reward is None:
        reward = trajectory.get('reward', 0.0)
    if isinstance(reward, (list, tuple)):
        return float(sum(float(value) for value in reward))
    return float(reward)


__all__ = ['StepReturnAdvantage']

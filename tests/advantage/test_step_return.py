# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from twinkle.advantage import GRPOAdvantage, StepReturnAdvantage


@pytest.mark.parametrize('scale', ['group', 'batch', 'none'])
def test_sample_advantages_without_step_rewards_match_grpo(scale):
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 3.0])
    expected = GRPOAdvantage()(rewards, num_generations=4, scale=scale)
    actual = StepReturnAdvantage()(rewards, num_generations=4, scale=scale)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize('scale', ['group', 'batch', 'none'])
def test_zero_step_rewards_match_grpo_for_ragged_episodes(scale):
    rewards = [0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 3.0]
    counts = [[2, 1], [1], [3, 1], [1, 1], [2, 2], [1], [2, 1], [1, 2]]
    step_rewards = [[0.0] * len(row) for row in counts]

    rows = StepReturnAdvantage(gamma=0.5).token_advantages(
        step_rewards,
        counts,
        rewards=rewards,
        num_generations=4,
        scale=scale,
    )
    expected = GRPOAdvantage()(rewards, num_generations=4, scale=scale).tolist()

    for index, (row, count) in enumerate(zip(rows, counts)):
        assert row == [expected[index]] * sum(count)


def test_per_turn_returns_are_discounted_backwards():
    advantage = StepReturnAdvantage()

    assert advantage.per_turn_returns([[1.0, 0.0, 2.0]], [0.0]) == [[3.0, 2.0, 2.0]]
    assert advantage.per_turn_returns([[1.0, 0.0, 2.0]], [0.0], gamma=0.5) == [[1.5, 1.0, 2.0]]
    assert advantage.per_turn_returns([[0.0, 0.0]], [1.0]) == [[1.0, 1.0]]
    assert advantage.per_turn_returns([[0.0, 0.0]], [1.0], terminal=False) == [[0.0, 0.0]]


def test_token_advantages_expand_each_turn_return():
    rows = StepReturnAdvantage().token_advantages(
        [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]],
        [[2, 3, 1], [1, 2, 2]],
        rewards=[0.0, 0.0],
        num_generations=2,
        scale='none',
    )

    assert rows == [[1.5, 1.5, 1.0, 1.0, 1.0, 1.0], [-1.5, -1.0, -1.0, -1.0, -1.0]]


def test_group_scale_centers_each_turn_independently():
    rows = StepReturnAdvantage().token_advantages(
        [[1.0, 0.0], [0.0, 0.0]],
        [[1, 1], [1, 1]],
        rewards=[1.0, 1.0],
        num_generations=2,
        scale='group',
    )

    assert rows[0][0] == pytest.approx(0.70710678, abs=1e-5)
    assert rows[1][0] == pytest.approx(-0.70710678, abs=1e-5)
    assert rows[0][1:] == [0.0]
    assert rows[1][1:] == [0.0]


def test_ragged_turn_columns_only_use_episodes_that_reached_them():
    rows = StepReturnAdvantage().token_advantages(
        [[1.0], [0.0, 1.0]],
        [[1], [1, 1]],
        rewards=[1.0, 2.0],
        num_generations=1,
        scale='none',
    )

    assert rows == [[-0.5], [0.5, 0.0]]


def test_multidimensional_terminal_rewards_are_summed_like_grpo():
    rows = StepReturnAdvantage().token_advantages(
        [[0.5], [0.0]],
        [[1], [1]],
        rewards=torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        num_generations=2,
        scale='none',
    )

    assert rows[0][0] == pytest.approx(0.25)
    assert rows[1][0] == pytest.approx(-0.25)


def test_from_trajectories_requires_verified_step_credit():
    trajectory = {
        'rewards': 1.0,
        'step_rewards': [0.5, 0.0],
        'turn_token_counts': [2, 1],
        'step_credit_valid': True,
    }

    assert StepReturnAdvantage().from_trajectories([trajectory]) == [[1.5, 1.5, 1.0]]


@pytest.mark.parametrize(('validity_present', 'validity'), [(False, None), (True, False), (True, None)])
def test_from_trajectories_rejects_missing_or_false_validity(validity_present, validity):
    trajectory = {
        'rewards': 1.0,
        'step_rewards': [0.5],
        'turn_token_counts': [1],
    }
    if validity_present:
        trajectory['step_credit_valid'] = validity

    with pytest.raises(ValueError, match='no verified step-credit data'):
        StepReturnAdvantage().from_trajectories([trajectory])


@pytest.mark.parametrize('field', ['step_rewards', 'turn_token_counts'])
def test_from_trajectories_rejects_missing_credit_fields(field):
    trajectory = {
        'rewards': 1.0,
        'step_rewards': [0.5],
        'turn_token_counts': [1],
        'step_credit_valid': True,
    }
    trajectory.pop(field)

    with pytest.raises(ValueError, match=f'missing {field}'):
        StepReturnAdvantage().from_trajectories([trajectory])


@pytest.mark.parametrize(
    ('step_rewards', 'turn_token_counts'),
    [
        ([[0.5, 1.0]], [[1]]),
        ([[0.5]], [[-1]]),
        ([[0.5]], [[1.5]]),
    ],
)
def test_invalid_turn_token_counts_are_rejected(step_rewards, turn_token_counts):
    with pytest.raises(ValueError):
        StepReturnAdvantage().token_advantages(
            step_rewards,
            turn_token_counts,
            rewards=[1.0],
        )


def test_invalid_gamma_is_rejected():
    with pytest.raises(ValueError, match='gamma'):
        StepReturnAdvantage(gamma=0.0)

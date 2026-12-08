# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from twinkle.advantage.arq_ppo import (
    ARQPPOAdvantage,
    compute_arq_turn_targets,
    normalize_turn_advantages,
)
from twinkle.data_format import turn_token_spans, validate_trajectory


def _encoded_actions(input_ids, action_positions):
    in_labels = [-100] * len(input_ids)
    in_mask = [0] * len(input_ids)
    for position in action_positions:
        in_labels[position] = input_ids[position]
        in_mask[position] = 1
    labels = in_labels[1:] + in_labels[:1]
    completion_mask = in_mask[1:] + in_mask[:1]
    return labels, completion_mask


def _trajectory(input_ids, action_positions, **fields):
    labels, completion_mask = _encoded_actions(input_ids, action_positions)
    row = {
        "episode_id": "episode-1",
        "group_key": 1,
        "messages": [],
        "input_ids": input_ids,
        "labels": labels,
        "completion_mask": completion_mask,
        "response_token_ids": [input_ids[position] for position in action_positions],
        "response_positions": [position - 1 for position in action_positions],
        "rollout_logps": [0.0] * len(action_positions),
    }
    row.update(fields)
    return row


def test_turn_targets_hand_calculated():
    targets = compute_arq_turn_targets(
        rewards=[1.0, 0.0],
        dones=[False, True],
        old_v_values=[0.5, 0.2],
        old_q_values=[0.7, 0.4],
        gamma=1.0,
        gae_lambda=0.5,
    )
    assert targets.advantages == pytest.approx([0.6, -0.2])
    assert targets.v_targets == pytest.approx([1.1, 0.0])
    assert targets.q_targets == pytest.approx([1.4, 0.0])
    assert targets.td_errors == pytest.approx([0.7, -0.2])


def test_q_target_can_bootstrap_from_next_state_value():
    targets = compute_arq_turn_targets(
        rewards=[1.0, 0.0],
        dones=[False, True],
        old_v_values=[0.5, 0.2],
        old_q_values=[0.7, 0.4],
        gamma=1.0,
        gae_lambda=0.5,
        q_bootstrap="v",
    )
    assert targets.q_targets == pytest.approx([1.2, 0.0])


def test_done_stops_bootstrap_and_trace():
    targets = compute_arq_turn_targets(
        rewards=[1.0, 2.0],
        dones=[True, False],
        old_v_values=[0.0, 0.0],
        old_q_values=[0.0, 0.0],
        gamma=1.0,
        gae_lambda=0.95,
    )
    assert targets.advantages == pytest.approx([1.0, 2.0])
    assert targets.q_targets == pytest.approx([1.0, 2.0])


def test_normalize_turn_advantages_uses_all_turns():
    values = normalize_turn_advantages([1.0, 3.0], enabled=True, epsilon=0.0)
    assert values == pytest.approx([-1.0, 1.0])


def test_advantage_writes_turn_targets_and_broadcasts_tokens():
    input_ids = [10, 11, 2, 3, 12, 13, 4, 14]
    trajectory = _trajectory(
        input_ids,
        [2, 3, 6],
        arq_turn_rewards=[0.0, 0.0],
        arq_turn_dones=[False, False],
    )
    assert turn_token_spans(trajectory) == [(0, 2), (2, 3)]

    value_out = {
        "arq_v_values": [torch.tensor([0.2, 0.3])],
        "arq_q_values": [torch.tensor([0.4, 0.5])],
        "field_frames": {"arq_v_values": "turn", "arq_q_values": "turn"},
    }
    scores = [{"rewards": {"orm": {"task": 1.0}}}]
    advantage = ARQPPOAdvantage(gamma=1.0, gae_lambda=0.95, normalize=False, reward_max=10.0)
    rows, summary = advantage._estimate(
        [trajectory],
        [[0.0, 0.0, 0.0]],
        scores,
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    row = rows[0]
    assert row["arq_turn_rewards"] == pytest.approx([0.0, 1.0])
    assert row["arq_turn_dones"] == [False, False]
    assert row["arq_turn_advantages"] == pytest.approx([0.765, 0.7])
    assert row["advantages"] == pytest.approx([0.765, 0.765, 0.7])
    assert row["returns"] == pytest.approx([0.965, 0.965, 1.0])
    assert row["arq_v_targets"] == pytest.approx([0.965, 1.0])
    assert row["arq_q_targets"] == pytest.approx([0.5, 1.0])
    assert summary["num_turns"] == 2
    validate_trajectory(row)


def test_q_minus_v_actually_changes_policy_advantage():
    input_ids = [10, 11, 2, 3, 12, 13, 4, 14]
    trajectory = _trajectory(input_ids, [2, 3, 6], arq_turn_rewards=[0.0, 0.0], arq_turn_dones=[False, False])
    value_out = {
        "arq_v_values": [torch.tensor([0.2, 0.3])],
        "arq_q_values": [torch.tensor([0.4, 0.5])],
        "field_frames": {"arq_v_values": "turn", "arq_q_values": "turn"},
    }
    advantage = ARQPPOAdvantage(normalize=False, policy_advantage="q_minus_v", reward_max=10.0)
    rows, summary = advantage._estimate(
        [trajectory],
        [[0.0, 0.0, 0.0]],
        [{"rewards": {"orm": {"task": 1.0}}}],
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    assert rows[0]["arq_turn_advantages"] == pytest.approx([0.2, 0.2])
    assert rows[0]["arq_q_targets"] == pytest.approx([0.3, 1.0])
    assert summary["policy_advantage"] == "q_minus_v"

    value_out["arq_q_values"] = [torch.tensor([0.6, 0.7])]
    changed, _ = advantage._estimate(
        [trajectory],
        [[0.0, 0.0, 0.0]],
        [{"rewards": {"orm": {"task": 1.0}}}],
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    assert changed[0]["arq_turn_advantages"] == pytest.approx([0.4, 0.4])


def test_env_close_is_not_double_counted_after_step_rewards():
    input_ids = [10, 11, 2, 12, 3]
    trajectory = _trajectory(
        input_ids,
        [2, 4],
        arq_turn_rewards=[1.0, 0.0],
        arq_turn_dones=[False, True],
        rewards={"env": 3.0},
    )
    value_out = {
        "arq_v_values": [torch.tensor([0.0, 0.0])],
        "arq_q_values": [torch.tensor([0.0, 0.0])],
        "field_frames": {"arq_v_values": "turn", "arq_q_values": "turn"},
    }
    advantage = ARQPPOAdvantage(normalize=False, reward_max=10.0)
    rows, _ = advantage._estimate(
        [trajectory],
        [[0.0, 0.0]],
        [{"rewards": {"orm": {}}}],
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    assert rows[0]["arq_turn_rewards"] == pytest.approx([1.0, 0.0])


def test_episode_outcome_is_added_once_to_the_final_collected_segment():
    first = _trajectory(
        [10, 11, 2, 12],
        [2],
        arq_turn_rewards=[0.25],
        arq_turn_dones=[False],
        segment_index=0,
        is_final_segment=False,
    )
    second = _trajectory(
        [10, 11, 3, 12],
        [2],
        arq_turn_rewards=[0.5],
        arq_turn_dones=[False],
        segment_index=1,
        is_final_segment=True,
    )
    value_out = {
        "arq_v_values": [torch.tensor([0.0]), torch.tensor([0.0])],
        "arq_q_values": [torch.tensor([0.0]), torch.tensor([0.0])],
        "field_frames": {"arq_v_values": "turn", "arq_q_values": "turn"},
    }
    advantage = ARQPPOAdvantage(normalize=False, reward_max=10.0)
    rows, summary = advantage._estimate(
        [first, second],
        [[0.0], [0.0]],
        [
            {"rewards": {"orm": {"task": 1.0}}},
            {"rewards": {"orm": {"task": 1.0}}},
        ],
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    assert rows[0]["arq_turn_rewards"] == pytest.approx([0.25])
    assert rows[1]["arq_turn_rewards"] == pytest.approx([1.5])
    assert summary["mean_reward"] == pytest.approx(0.875)

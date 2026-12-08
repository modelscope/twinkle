import copy

import pytest

from cookbook.rl.arq_ppo import mbpp_calibration
from cookbook.rl.arq_ppo.mbpp_calibration import spearman, summarize_calibration
from twinkle.data_format import pack_user_data


def test_spearman_handles_ties_and_constant_inputs():
    assert spearman([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 2.0, 4.0]) == pytest.approx(1.0)
    assert spearman([1.0, 1.0], [1.0, 2.0]) is None


def test_calibration_scores_q_and_v_against_realized_returns():
    records = [
        {"task_id": 511, "v": 0.1, "q": 0.8, "actual_return": 1.0},
        {"task_id": 511, "v": 0.1, "q": 0.2, "actual_return": 0.0},
        {"task_id": 512, "v": 0.4, "q": 0.3, "actual_return": 0.0},
        {"task_id": 512, "v": 0.4, "q": 0.9, "actual_return": 2.0},
    ]
    summary = summarize_calibration(records, reward_max=2.0)
    assert summary["states"] == 2
    assert summary["continuations"] == 4
    assert summary["q_spearman"] == pytest.approx(0.9**0.5)
    assert summary["v_spearman"] == pytest.approx(1.0)
    assert summary["best_continuation_hit_rate"] == 1.0
    assert summary["nontrivial_states"] == 2
    assert summary["nontrivial_best_continuation_hit_rate"] == 1.0
    assert summary["mean_best_return_regret"] == 0.0
    assert summary["max_within_state_v_spread"] == 0.0
    assert summary["out_of_range_returns"] == 0


def test_calibration_does_not_fold_terminal_reward_twice(monkeypatch):
    rows = [
        {
            "episode_id": f"episode-{index}",
            "user_data": pack_user_data({"mbpp_payload": {"task_id": 511}}),
            "arq_turn_rewards": [1.0, 1.0],
            "rewards": {"env": 1.0},
        }
        for index in range(2)
    ]
    monkeypatch.setattr(mbpp_calibration, "make_calibration_prompts", lambda _count, **_kwargs: [object(), object()])
    monkeypatch.setattr(mbpp_calibration, "finalize_rollout_rewards", lambda rows: rows)

    class FakeARQ:
        config = type(
            "Config",
            (),
            {"gamma": 1.0, "reward_max": 7.0, "policy_advantage": "q_minus_v"},
        )()

        def prepare_batch(self, _policy, rows, scores=None):
            assert scores is None
            prepared = copy.deepcopy(rows)
            for row in prepared:
                row["arq_old_v_values"] = [0.0, 0.0]
                row["arq_old_q_values"] = [0.0, 0.0]
            return prepared, {}

    result = mbpp_calibration.collect_calibration(
        object(),
        lambda _prompts: copy.deepcopy(rows),
        FakeARQ(),
        states=1,
        branches=2,
        seed=7,
    )
    assert [row["actual_return"] for row in result["records"]] == [2.0, 2.0]

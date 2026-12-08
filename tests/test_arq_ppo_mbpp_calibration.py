import pytest

from cookbook.rl.arq_ppo.mbpp_calibration import spearman, summarize_calibration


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
    assert summary["mean_best_return_regret"] == 0.0
    assert summary["max_within_state_v_spread"] == 0.0
    assert summary["out_of_range_returns"] == 0

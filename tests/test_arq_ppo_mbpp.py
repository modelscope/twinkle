import copy
from types import SimpleNamespace

import json
import pytest

from cookbook.rl.arq_ppo import mbpp_benchmark
from twinkle.data_format import pack_user_data, user_data_get
from twinkle_agentic.envs import OpenEnvClient
from twinkle_agentic.envs.base import StepResult


def fake_full_dataset():
    return tuple(
        {
            "task_id": task_id,
            "text": f"task {task_id}",
            "code": f"def solution():\n    return {task_id}",
            "test_list": [f"assert solution() == {task_id}"],
            "test_setup_code": "",
        }
        for task_id in range(1, 975)
    )


def test_official_mbpp_split_boundaries(monkeypatch):
    monkeypatch.setattr(mbpp_benchmark, "read_full_mbpp", fake_full_dataset)
    assert len(mbpp_benchmark.official_split("prompt")) == 10
    assert len(mbpp_benchmark.official_split("test")) == 500
    assert len(mbpp_benchmark.official_split("validation")) == 90
    assert len(mbpp_benchmark.official_split("train")) == 374
    assert mbpp_benchmark.official_split("test")[0]["task_id"] == 11
    assert mbpp_benchmark.official_split("test")[-1]["task_id"] == 510
    assert mbpp_benchmark.official_split("train")[0]["task_id"] == 601
    assert mbpp_benchmark.official_split("train")[-1]["task_id"] == 974


def test_mbpp_group_and_eval_protocol(monkeypatch):
    monkeypatch.setattr(mbpp_benchmark, "read_full_mbpp", fake_full_dataset)
    group = mbpp_benchmark.make_sampled_prompts(0, sample_count=4, seed=20261207)
    task_ids = [user_data_get(row["user_data"], "mbpp_payload")["task_id"] for row in group]
    assert len(set(task_ids)) == 1
    assert len({row["episode_id"] for row in group}) == 4
    eval_rows = mbpp_benchmark.make_eval_prompts(64, seed=99102026)
    assert [user_data_get(row["user_data"], "mbpp_payload")["task_id"] for row in eval_rows] == list(range(11, 75))
    assert all(user_data_get(row["user_data"], "sampling_params")["temperature"] == 0.0 for row in eval_rows)
    mbpp_benchmark.assert_split_disjoint(
        train_seed=20261207,
        eval_seed=99102026,
        train_count=100,
        eval_count=64,
    )
    assert mbpp_benchmark.eval_set_digest(seed=1, count=64) == mbpp_benchmark.eval_set_digest(seed=2, count=64)
    calibration = mbpp_benchmark.make_calibration_prompts(20, branches=3, seed=77102026)
    assert len(calibration) == 60
    assert {user_data_get(row["user_data"], "mbpp_payload")["task_id"] for row in calibration} == set(range(511, 531))
    assert len({row["episode_id"] for row in calibration}) == 60


def test_mbpp_terminal_reward_and_metrics():
    row = {
        "episode_id": "episode",
        "user_data": pack_user_data({"mbpp_payload": {"task_id": 11}}),
        "arq_turn_rewards": [0.0, 0.0],
        "arq_turn_dones": [False, False],
        "episode_end": {"reward": 1.0, "pass_rate": 1.0, "submitted": True},
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "submit_solution", "arguments": json.dumps({"code": "pass"})}}],
            }
        ],
    }
    result = mbpp_benchmark.finalize_rollout_rewards([copy.deepcopy(row)])[0]
    assert result["arq_turn_rewards"] == [0.0, 1.0]
    assert result["arq_turn_dones"] == [False, True]
    assert result["rewards"]["env"] == 1.0
    summary = mbpp_benchmark.summarize_rollouts([result], set())
    assert summary["success_rate"] == 1.0
    assert summary["test_pass_rate"] == 1.0
    assert summary["submission_rate"] == 1.0
    assert summary["invalid_tool_rate"] == 0.0


def test_process_and_terminal_rewards_fit_the_value_range():
    row = {
        "episode_id": "episode",
        "arq_turn_rewards": [1.0, 0.0],
        "arq_turn_dones": [False, False],
        "episode_end": {"reward": 1.0, "pass_rate": 1.0, "submitted": True},
    }
    result = mbpp_benchmark.finalize_rollout_rewards([row])[0]
    assert sum(result["arq_turn_rewards"]) == 2.0
    assert mbpp_benchmark.REWARD_MAX >= sum(result["arq_turn_rewards"])
    worst_negative = {
        "episode_id": "negative",
        "arq_turn_rewards": [-1.0] * mbpp_benchmark.MAX_TURNS,
        "arq_turn_dones": [False] * mbpp_benchmark.MAX_TURNS,
        "episode_end": {"reward": 0.0, "pass_rate": 0.0, "submitted": False},
    }
    negative_result = mbpp_benchmark.finalize_rollout_rewards([worst_negative])[0]
    assert abs(sum(negative_result["arq_turn_rewards"])) <= mbpp_benchmark.REWARD_MAX


def test_mbpp_missing_score_is_rejected():
    with pytest.raises(RuntimeError, match="hidden-test outcome"):
        mbpp_benchmark.finalize_rollout_rewards([{"episode_id": "missing"}])


def test_process_mbpp_rewards_only_visible_test_deltas(monkeypatch):
    session = type("Session", (), {})()
    monkeypatch.setattr(OpenEnvClient, "_open", lambda _self, _trajectory: (session, StepResult()))
    monkeypatch.setattr(OpenEnvClient, "_step", lambda _self, _state, _name, _arguments: StepResult(observation="ok"))
    env = object.__new__(mbpp_benchmark.MBPPCodeEnv)
    sample = {
        "task_id": 602,
        "prompt": "task",
        "code": "def first_repeated_char(value): return value[0]",
        "test_list": ["assert first_repeated_char('ab') == 'a'", "assert first_repeated_char('cd') == 'c'"],
        "test_setup_code": "",
    }
    state, _ = env._open({"user_data": pack_user_data({"mbpp_payload": sample})})
    assert state.visible_test == sample["test_list"][0]
    assert state.process_pass_rate == 0.0
    outcomes = iter([True, True, False])

    def execute(action):
        passed = next(outcomes)
        return SimpleNamespace(observation=SimpleNamespace(stdout=f"{passed}\n", exit_code=0))

    state.execute = execute
    rewards = [env._step(state, "run_python", {"code": "pass"}).reward for _ in range(3)]
    assert rewards == [1.0, 0.0, -1.0]
    assert state.process_pass_rate == 0.0

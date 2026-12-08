import sys
from pathlib import Path

import pytest

from twinkle.data_format import pack_user_data, user_data_get

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cookbook" / "rl" / "arq_ppo"))

from benchmark_env import (  # noqa: E402
    EVAL_TEMPERATURE,
    FAILED_TOOL_PENALTY,
    NO_TOOL_PENALTY,
    WorkflowEnv,
    assert_split_disjoint,
    eval_set_digest,
    finalize_rollout_rewards,
    make_eval_prompts,
    make_prompts,
    make_sampled_prompts,
    rollout_is_solved,
    tool_call_is_valid,
)
from baseline_grpo import make_grpo_prompts  # noqa: E402


@pytest.mark.parametrize("env_name", ["counting", "workflow"])
def test_train_eval_tasks_are_disjoint(env_name):
    assert_split_disjoint(
        train_seed=20261207,
        eval_seed=99102026,
        train_count=100,
        eval_count=64,
        env_name=env_name,
    )


def test_eval_manifest_is_fixed_and_repeated():
    first = make_eval_prompts(64, seed=99102026, repeats=3, env_name="counting")
    second = make_eval_prompts(64, seed=99102026, repeats=3, env_name="counting")
    assert first == second
    assert len(first) == 192
    assert len({row["episode_id"] for row in first}) == 192
    assert all(
        user_data_get(row["user_data"], "sampling_params", {})["temperature"] == EVAL_TEMPERATURE for row in first
    )
    assert eval_set_digest(seed=99102026, count=64, env_name="counting") == eval_set_digest(
        seed=99102026,
        count=64,
        env_name="counting",
    )


def test_prompts_include_tool_use_demonstration():
    counting = make_prompts(1, seed=20261207, split="train", env_name="counting")[0]
    workflow = make_prompts(1, seed=20261207, split="train", env_name="workflow")[0]
    assert any(message.get("tool_calls") for message in counting["messages"])
    assert any(message.get("tool_calls") for message in workflow["messages"])


def test_grpo_group_samples_use_distinct_sampling_seeds():
    prompts = make_grpo_prompts(step=3)
    seeds = [
        user_data_get(prompt["user_data"], "sampling_params", {})["seed"]
        for prompt in prompts
    ]
    assert len(prompts) == 4
    assert len(set(seeds)) == 4


def test_all_methods_can_share_one_task_with_four_independent_samples():
    prompts = make_sampled_prompts(
        7,
        sample_count=4,
        seed=20261207,
        env_name="counting",
    )
    tasks = {
        (
            user_data_get(prompt["user_data"], "start"),
            user_data_get(prompt["user_data"], "target"),
        )
        for prompt in prompts
    }
    seeds = {
        user_data_get(prompt["user_data"], "sampling_params", {})["seed"]
        for prompt in prompts
    }
    assert len(tasks) == 1
    assert len(seeds) == 4


def test_terminal_reward_penalizes_silent_and_failed_episodes():
    silent = {
        "messages": [
            {"role": "tool", "content": "current=4, target=4 solved", "few_shot": True},
        ],
        "arq_turn_rewards": [0.0],
    }
    failed_tool = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "adjust", "arguments": {"delta": 99}},
                    }
                ],
            }
        ],
        "arq_turn_rewards": [-0.3],
    }
    solved = {
        "messages": [{"role": "tool", "content": "current=4, target=4 solved"}],
        "arq_turn_rewards": [1.9],
    }

    rows = finalize_rollout_rewards([silent, failed_tool, solved], env_name="counting")
    assert rows[0]["arq_turn_rewards"] == [pytest.approx(NO_TOOL_PENALTY)]
    assert rows[1]["arq_turn_rewards"] == [pytest.approx(-0.3 + FAILED_TOOL_PENALTY)]
    assert rows[2]["arq_turn_rewards"] == [pytest.approx(1.9)]
    assert rollout_is_solved(rows[2])
    assert not rollout_is_solved(rows[1])


def test_workflow_requires_ordered_tools_and_emits_turn_rewards():
    env = WorkflowEnv()
    trajectory = {
        "user_data": pack_user_data(
            {
                "product": "widget",
                "quantity": 3,
                "stock": 5,
                "request_id": "ORD-1000",
                "sku": "SKU-1234",
                "reservation": "RSV-1234",
                "invoice": "INV-1234",
            }
        )
    }
    env.reset("episode", trajectory)
    premature = env.step("episode", "reserve", {"sku": "SKU-1234", "quantity": 3})
    assert premature.done is False
    assert premature.reward < 0

    catalog = env.step("episode", "catalog", {"product": "widget"})
    assert "SKU-1234" in catalog.observation
    assert catalog.reward == pytest.approx(0.1)

    reserve = env.step("episode", "reserve", {"sku": "SKU-1234", "quantity": 3})
    assert "RSV-1234" in reserve.observation
    assert reserve.reward == pytest.approx(0.1)

    invoice = env.step("episode", "invoice", {"quantity": 3})
    assert "INV-1234" in invoice.observation
    assert invoice.reward == pytest.approx(0.1)

    shipped = env.step(
        "episode",
        "ship",
        {"reservation": "RSV-1234", "invoice": "INV-1234"},
    )
    assert shipped.done is True
    assert "solved" in shipped.observation
    assert env.close("episode") == pytest.approx(1.9)


def test_workflow_requires_backorder_when_stock_is_short():
    env = WorkflowEnv()
    trajectory = {
        "user_data": pack_user_data(
            {
                "product": "sensor",
                "quantity": 4,
                "stock": 1,
                "request_id": "ORD-1001",
                "sku": "SKU-5678",
                "reservation": "RSV-5678",
                "invoice": "INV-5678",
            }
        )
    }
    env.reset("episode", trajectory)
    env.step("episode", "catalog", {"product": "sensor"})
    rejected = env.step("episode", "reserve", {"sku": "SKU-5678", "quantity": 4})
    assert rejected.reward < 0
    backorder = env.step("episode", "backorder", {"sku": "SKU-5678", "shortfall": 3})
    assert backorder.reward == pytest.approx(0.1)

    invoice = env.step("episode", "invoice", {"quantity": 4})
    assert invoice.reward == pytest.approx(0.1)
    shipped = env.step(
        "episode",
        "ship",
        {"reservation": "RSV-5678", "invoice": "INV-5678"},
    )
    assert shipped.done is True


def test_workflow_tool_schema_validation():
    assert tool_call_is_valid("catalog", {"product": "widget"}, env_name="workflow")
    assert tool_call_is_valid("reserve", {"sku": "SKU-1", "quantity": 2}, env_name="workflow")
    assert tool_call_is_valid("backorder", {"sku": "SKU-1", "shortfall": 2}, env_name="workflow")
    assert tool_call_is_valid("invoice", {"quantity": 2}, env_name="workflow")
    assert tool_call_is_valid(
        "ship",
        {"reservation": "RSV-1", "invoice": "INV-1"},
        env_name="workflow",
    )
    assert not tool_call_is_valid("ship", {}, env_name="workflow")

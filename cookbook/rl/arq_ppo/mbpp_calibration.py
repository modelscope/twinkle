"""Measure ARQ Q/V against realized returns on fixed validation-state branches."""

from __future__ import annotations
import math
from collections import defaultdict
from typing import Any

try:
    from mbpp_benchmark import finalize_rollout_rewards, make_calibration_prompts
except ModuleNotFoundError as error:
    if error.name != "mbpp_benchmark":
        raise
    from cookbook.rl.arq_ppo.mbpp_benchmark import finalize_rollout_rewards, make_calibration_prompts

from twinkle.data_format import user_data_get


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0 + 1.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def spearman(left: list[float], right: list[float]) -> float | None:
    """Spearman correlation with average ranks for ties; constants have no correlation."""
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks = _ranks(left)
    right_ranks = _ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    left_centered = [value - left_mean for value in left_ranks]
    right_centered = [value - right_mean for value in right_ranks]
    denominator = math.sqrt(
        sum(value * value for value in left_centered) * sum(value * value for value in right_centered)
    )
    if denominator == 0.0:
        return None
    return sum(a * b for a, b in zip(left_centered, right_centered, strict=True)) / denominator


def summarize_calibration(records: list[dict[str, Any]], *, reward_max: float) -> dict[str, Any]:
    if not records:
        raise ValueError("calibration requires at least one continuation")
    states: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        states[int(record["task_id"])].append(record)

    state_v = []
    state_returns = []
    hits = 0
    regrets = []
    nontrivial_hits = 0
    nontrivial_regrets = []
    max_v_spread = 0.0
    for branches in states.values():
        if len(branches) < 2:
            raise ValueError("each calibration state requires at least two continuations")
        v_values = [float(row["v"]) for row in branches]
        returns = [float(row["actual_return"]) for row in branches]
        state_v.append(sum(v_values) / len(v_values))
        state_returns.append(sum(returns) / len(returns))
        predicted = max(range(len(branches)), key=lambda index: float(branches[index]["q"]))
        best_return = max(returns)
        hits += int(returns[predicted] == best_return)
        regrets.append(best_return - returns[predicted])
        if best_return > min(returns):
            nontrivial_hits += int(returns[predicted] == best_return)
            nontrivial_regrets.append(best_return - returns[predicted])
        max_v_spread = max(max_v_spread, max(v_values) - min(v_values))

    predicted_q = [float(row["q"]) for row in records]
    realized_returns = [float(row["actual_return"]) for row in records]
    count = len(records)
    state_count = len(states)
    return {
        "states": state_count,
        "continuations": count,
        "q_spearman": spearman(predicted_q, realized_returns),
        "v_spearman": spearman(state_v, state_returns),
        "q_mae": sum(abs(q - actual) for q, actual in zip(predicted_q, realized_returns, strict=True)) / count,
        "v_mae": sum(abs(v - actual) for v, actual in zip(state_v, state_returns, strict=True)) / state_count,
        "q_bias": sum(q - actual for q, actual in zip(predicted_q, realized_returns, strict=True)) / count,
        "v_bias": sum(v - actual for v, actual in zip(state_v, state_returns, strict=True)) / state_count,
        "best_continuation_hit_rate": hits / state_count,
        "mean_best_return_regret": sum(regrets) / state_count,
        "nontrivial_states": len(nontrivial_regrets),
        "nontrivial_best_continuation_hit_rate": (
            nontrivial_hits / len(nontrivial_regrets) if nontrivial_regrets else None
        ),
        "nontrivial_mean_best_return_regret": (
            sum(nontrivial_regrets) / len(nontrivial_regrets) if nontrivial_regrets else None
        ),
        "max_within_state_v_spread": max_v_spread,
        "out_of_range_returns": sum(abs(value) > reward_max for value in realized_returns),
    }


def collect_calibration(
    policy,
    rollout,
    arq,
    *,
    states: int,
    branches: int,
    seed: int,
) -> dict[str, Any]:
    prompts = make_calibration_prompts(states, branches=branches, seed=seed)
    rows = finalize_rollout_rewards(rollout(prompts))
    # The rows already carry the terminal score on their last turn. Passing it
    # again as ORM would fold the same outcome into that turn twice.
    prepared, advantage_summary = arq.prepare_batch(policy, rows)
    gamma = float(arq.config.gamma)
    records = []
    for row in prepared:
        rewards = [float(value) for value in row.get("arq_turn_rewards") or []]
        if not rewards or not row.get("arq_old_v_values") or not row.get("arq_old_q_values"):
            raise RuntimeError("calibration trajectory has no turn-level ARQ values")
        actual_return = sum(value * gamma**index for index, value in enumerate(rewards))
        records.append(
            {
                "episode_id": row.get("episode_id"),
                "task_id": user_data_get(row.get("user_data"), "mbpp_payload")["task_id"],
                "v": float(row["arq_old_v_values"][0]),
                "q": float(row["arq_old_q_values"][0]),
                "actual_return": actual_return,
                "turn_rewards": rewards,
                "success": bool(float((row.get("rewards") or {}).get("env", 0.0)) >= 1.0),
            }
        )
    return {
        "protocol": {
            "split": "validation",
            "seed": seed,
            "states": states,
            "branches_per_state": branches,
            "gamma": gamma,
            "reward_max": float(arq.config.reward_max),
            "policy_advantage": arq.config.policy_advantage,
        },
        "advantage_summary": advantage_summary,
        "records": records,
        "summary": summarize_calibration(records, reward_max=float(arq.config.reward_max)),
    }


__all__ = ["collect_calibration", "spearman", "summarize_calibration"]

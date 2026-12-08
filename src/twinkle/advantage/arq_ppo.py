# Copyright (c) ModelScope Contributors. All rights reserved.
"""Turn-level targets for Autoregressive Q PPO."""

from __future__ import annotations
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from twinkle import remote_class, remote_function
from twinkle.data_format import turn_token_spans
from .base import Advantage, _absmean, _check_unit, _mean, weighted_score


@dataclass
class ARQTurnTargets:
    """Per-turn targets computed over one ordered episode."""

    advantages: list[float]
    gae: list[float]
    v_targets: list[float]
    q_targets: list[float]
    td_errors: list[float]


def compute_arq_turn_targets(
    rewards: Sequence[float],
    dones: Sequence[bool],
    old_v_values: Sequence[float],
    old_q_values: Sequence[float],
    *,
    gamma: float,
    gae_lambda: float,
    q_bootstrap: str = "q",
) -> ARQTurnTargets:
    """Compute turn-level GAE, lambda-return V targets, and Q targets."""
    gamma = _check_unit("gamma", float(gamma))
    gae_lambda = _check_unit("gae_lambda", float(gae_lambda))
    if q_bootstrap not in {"q", "v"}:
        raise ValueError(f"ARQ q_bootstrap must be 'q' or 'v', got {q_bootstrap!r}")
    rows = [list(rewards), list(dones), list(old_v_values), list(old_q_values)]
    lengths = {len(row) for row in rows}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError(
            f"ARQ turn inputs must be non-empty and equal length, got lengths {[len(row) for row in rows]}"
        )

    rewards_t = torch.as_tensor(rows[0], dtype=torch.float32)
    dones_t = torch.as_tensor(rows[1], dtype=torch.bool)
    values_t = torch.as_tensor(rows[2], dtype=torch.float32)
    q_values_t = torch.as_tensor(rows[3], dtype=torch.float32)
    if not torch.isfinite(rewards_t).all():
        raise ValueError("ARQ turn rewards contain NaN or Inf")
    if not torch.isfinite(values_t).all() or not torch.isfinite(q_values_t).all():
        raise ValueError("ARQ old V/Q values contain NaN or Inf")

    length = rewards_t.numel()
    advantages = torch.zeros_like(rewards_t)
    v_targets = torch.zeros_like(rewards_t)
    q_targets = torch.zeros_like(rewards_t)
    td_errors = torch.zeros_like(rewards_t)
    last_gae = torch.zeros((), dtype=rewards_t.dtype)
    for position in range(length - 1, -1, -1):
        continuation = 0.0 if bool(dones_t[position]) else 1.0
        next_value = values_t[position + 1] if position + 1 < length else torch.zeros(())
        td_target = rewards_t[position] + gamma * continuation * next_value
        td_error = td_target - values_t[position]
        last_gae = td_error + gamma * gae_lambda * continuation * last_gae
        advantages[position] = last_gae
        td_errors[position] = td_error
        v_targets[position] = values_t[position] + last_gae
        next_q = q_values_t[position + 1] if position + 1 < length else torch.zeros(())
        next_q_target = next_value if q_bootstrap == "v" else next_q
        q_targets[position] = rewards_t[position] + gamma * continuation * next_q_target

    return ARQTurnTargets(
        advantages=advantages.tolist(),
        gae=advantages.tolist(),
        v_targets=v_targets.tolist(),
        q_targets=q_targets.tolist(),
        td_errors=td_errors.tolist(),
    )


def normalize_turn_advantages(
    values: Sequence[float],
    *,
    enabled: bool = True,
    epsilon: float = 1e-6,
) -> list[float]:
    """Whiten advantages over all turns, matching PPO's unique-turn statistic."""
    tensor = torch.as_tensor(list(values), dtype=torch.float32)
    if not enabled or tensor.numel() <= 1:
        return tensor.tolist()
    tensor = (tensor - tensor.mean()) * torch.rsqrt(tensor.var(unbiased=False) + epsilon)
    return tensor.tolist()


@remote_class(execute="first")
class ARQPPOAdvantage(Advantage):
    """Convert single-rollout turn rewards and shared-head V/Q into ARQ targets."""

    _token_level = True

    def __init__(
        self,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        normalize: bool = True,
        reward_weights: Sequence[float] | None = None,
        env_reward_weight: float = 1.0,
        reward_max: float = 1.0,
        policy_advantage: str = "v_gae",
    ):
        if reward_max <= 0:
            raise ValueError(f"ARQ reward_max must be positive, got {reward_max}")
        if policy_advantage not in {"v_gae", "q_minus_v"}:
            raise ValueError(f"ARQ policy_advantage must be 'v_gae' or 'q_minus_v', got {policy_advantage!r}")
        self.reward_max = float(reward_max)
        self.policy_advantage = policy_advantage
        super().__init__(
            gamma=gamma,
            gae_lambda=gae_lambda,
            normalize=normalize,
            reward_weights=reward_weights,
            env_reward_weight=env_reward_weight,
        )

    @remote_function(execute="first", collect="first", lazy_collect=False, stash=(0,))
    def __call__(self, trajs, **kwargs):
        return self._call(trajs, **kwargs)

    @staticmethod
    def _turn_lane(out: Any, field: str, trajs: list[dict[str, Any]]) -> list[list[float]]:
        if out is None:
            raise ValueError(f"ARQPPOAdvantage requires value_out carrying {field!r}")
        rows = out.get(field)
        if rows is None:
            raise ValueError(
                f'value_out carries no {field!r}; run forward_only with output_fields=("arq_v_values", "arq_q_values")'
            )
        frame = (out.get("field_frames") or {}).get(field)
        if frame is not None and frame != "turn":
            raise ValueError(f'ARQ field {field!r} is {frame!r}-framed, expected "turn"')
        if len(rows) != len(trajs):
            raise ValueError(f"{field!r} carries {len(rows)} rows for {len(trajs)} trajectories")
        return [[float(value) for value in (row.tolist() if hasattr(row, "tolist") else row)] for row in rows]

    def _final_outcome(self, traj: dict[str, Any], score: dict[str, Any], *, captured_step_reward: bool) -> float:
        """Fold the driver's ORM lane and rollout-owned terminal facts onto the last turn."""
        orm = list(((score.get("rewards") or {}).get("orm") or {}).values())
        value = weighted_score(orm, self.reward_weights)
        total = 0.0 if value != value else float(value)

        rewards = traj.get("rewards") or {}
        check = rewards.get("check")
        if check is not None and float(check) == float(check):
            total += self.env_reward_weight * float(check)

        # Env close returns the cumulative session reward.  When step results already
        # exposed rewards, folding close again would count the same signal twice.
        env = rewards.get("env")
        if not captured_step_reward and env is not None and float(env) == float(env):
            total += self.env_reward_weight * float(env)
        return total

    def _estimate(self, trajs, rollout_logps, scores, *, ref_out, teacher_out, old_out, value_out, global_step=0):
        if teacher_out is not None or old_out is not None:
            raise ValueError("ARQPPOAdvantage reads value_out and optional ref_out only")
        if value_out is None:
            raise ValueError("ARQPPOAdvantage requires value_out with arq_v_values/arq_q_values")

        old_v_rows = self._turn_lane(value_out, "arq_v_values", trajs)
        old_q_rows = self._turn_lane(value_out, "arq_q_values", trajs)
        ref_logps = self._lane("ref_out", ref_out, "logps", trajs) if ref_out is not None else None

        entries: list[dict[str, Any]] = []
        episode_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        episode_rows: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)
        row_spans: list[list[tuple[int, int]]] = []
        for row_index, (traj, _score, old_v, old_q) in enumerate(
            zip(trajs, scores, old_v_rows, old_q_rows, strict=False)
        ):
            spans = list(turn_token_spans(traj))
            row_spans.append(spans)
            if not spans:
                raise ValueError(f"trajectory {traj.get('episode_id')!r} has no trainable turns")
            if len(old_v) != len(spans) or len(old_q) != len(spans):
                raise ValueError(
                    f"trajectory {traj.get('episode_id')!r} has {len(spans)} turns but "
                    f"V/Q lanes carry {len(old_v)}/{len(old_q)}"
                )

            turn_rewards = list(traj.get("arq_turn_rewards") or [0.0] * len(spans))
            turn_dones = list(traj.get("arq_turn_dones") or [False] * len(spans))
            if len(turn_rewards) != len(spans) or len(turn_dones) != len(spans):
                raise ValueError(
                    f"trajectory {traj.get('episode_id')!r} has {len(spans)} turns but "
                    f"reward/done lanes carry {len(turn_rewards)}/{len(turn_dones)}"
                )
            captured_step_reward = any(abs(float(value)) > 0.0 for value in turn_rewards)

            episode = str(traj.get("episode_id", f"row-{row_index}"))
            segment = int(traj.get("segment_index") or 0)
            episode_rows[episode].append((segment, row_index, captured_step_reward))
            for local_turn, (reward, done, old_value, old_q_value) in enumerate(
                zip(turn_rewards, turn_dones, old_v, old_q, strict=False)
            ):
                entry = {
                    "_index": len(entries),
                    "row": row_index,
                    "episode": episode,
                    "segment": segment,
                    "local_turn": local_turn,
                    "reward": float(reward),
                    "done": bool(done),
                    "old_v": float(old_value),
                    "old_q": float(old_q_value),
                }
                entries.append(entry)
                episode_entries[episode].append(entry)

        # Episode-level outcome belongs to the last turn of the final segment, not to
        # every collected segment. Segment-collected rows otherwise each look terminal
        # and the same ORM/check/env reward is counted once per row.
        for episode, rows in episode_rows.items():
            marked = [
                row
                for row in rows
                if trajs[row[1]].get("is_final_segment") is not None and bool(trajs[row[1]]["is_final_segment"])
            ]
            if len(marked) > 1:
                raise ValueError(f"episode {episode!r} carries more than one final segment")
            final_segment, final_row, _ = marked[0] if marked else max(rows, key=lambda row: (row[0], row[1]))
            captured_any_step_reward = any(row[2] for row in rows)
            final_outcome = self._final_outcome(
                trajs[final_row],
                scores[final_row],
                captured_step_reward=captured_any_step_reward,
            )
            target_entries = [
                entry
                for entry in episode_entries[episode]
                if entry["row"] == final_row and entry["segment"] == final_segment
            ]
            if not target_entries:
                raise ValueError(f"episode {episode!r} final segment has no trainable turns")
            target_entries[-1]["reward"] += final_outcome

        raw_advantages: dict[int, float] = {}
        v_targets: dict[int, float] = {}
        q_targets: dict[int, float] = {}
        td_errors: dict[int, float] = {}
        clipped_targets = 0
        for episode_entries_for_id in episode_entries.values():
            ordered = sorted(episode_entries_for_id, key=lambda item: (item["segment"], item["local_turn"]))
            keys = [(item["segment"], item["local_turn"]) for item in ordered]
            if len(set(keys)) != len(keys):
                raise ValueError(f"episode {ordered[0]['episode']!r} carries duplicate segment/turn indices")
            result = compute_arq_turn_targets(
                [item["reward"] for item in ordered],
                [item["done"] for item in ordered],
                [item["old_v"] for item in ordered],
                [item["old_q"] for item in ordered],
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                q_bootstrap="v" if self.policy_advantage == "q_minus_v" else "q",
            )
            for index, item in enumerate(ordered):
                entry_index = item["_index"]
                raw_advantages[entry_index] = (
                    item["old_q"] - item["old_v"] if self.policy_advantage == "q_minus_v" else result.advantages[index]
                )
                raw_v = result.v_targets[index]
                raw_q = result.q_targets[index]
                clipped_targets += int(abs(raw_v) > self.reward_max) + int(abs(raw_q) > self.reward_max)
                v_targets[entry_index] = min(self.reward_max, max(-self.reward_max, raw_v))
                q_targets[entry_index] = min(self.reward_max, max(-self.reward_max, raw_q))
                td_errors[entry_index] = result.td_errors[index]

        normalized = normalize_turn_advantages(
            [raw_advantages[index] for index in range(len(entries))],
            enabled=self.normalize,
        )

        row_turn_advantages: list[list[float]] = []
        row_v_targets: list[list[float]] = []
        row_q_targets: list[list[float]] = []
        row_td_errors: list[list[float]] = []
        row_old_v: list[list[float]] = []
        row_old_q: list[list[float]] = []
        row_turn_rewards: list[list[float]] = []
        row_turn_dones: list[list[bool]] = []
        for row_index in range(len(trajs)):
            row_entry_indices = [i for i, entry in enumerate(entries) if entry["row"] == row_index]
            row_turn_advantages.append([normalized[i] for i in row_entry_indices])
            row_v_targets.append([v_targets[i] for i in row_entry_indices])
            row_q_targets.append([q_targets[i] for i in row_entry_indices])
            row_td_errors.append([td_errors[i] for i in row_entry_indices])
            row_old_v.append([entries[i]["old_v"] for i in row_entry_indices])
            row_old_q.append([entries[i]["old_q"] for i in row_entry_indices])
            row_turn_rewards.append([entries[i]["reward"] for i in row_entry_indices])
            row_turn_dones.append([entries[i]["done"] for i in row_entry_indices])

        token_advantages: list[list[float]] = []
        token_returns: list[list[float]] = []
        for row_index, spans in enumerate(row_spans):
            advantages_row = [0.0] * len(trajs[row_index]["response_token_ids"])
            returns_row = [0.0] * len(advantages_row)
            for turn_index, (start, end) in enumerate(spans):
                advantages_row[start:end] = [row_turn_advantages[row_index][turn_index]] * (end - start)
                returns_row[start:end] = [row_v_targets[row_index][turn_index]] * (end - start)
            token_advantages.append(advantages_row)
            token_returns.append(returns_row)

        columns = {
            "advantages": token_advantages,
            "returns": token_returns,
            "old_logps": rollout_logps,
            "arq_turn_rewards": row_turn_rewards,
            "arq_turn_dones": row_turn_dones,
            "arq_old_v_values": row_old_v,
            "arq_old_q_values": row_old_q,
            "arq_v_targets": row_v_targets,
            "arq_q_targets": row_q_targets,
            "arq_turn_advantages": row_turn_advantages,
        }
        if ref_logps is not None:
            columns["ref_logps"] = ref_logps
        new_trajs = self._write_back(trajs, columns)
        return new_trajs, {
            "estimator": type(self).__name__,
            "num_rows": len(trajs),
            "num_turns": len(entries),
            "policy_advantage": self.policy_advantage,
            "absmean_raw_advantage": _absmean([[raw_advantages[index] for index in range(len(entries))]]),
            "mean_advantage": _mean(row_turn_advantages),
            "absmean_advantage": _absmean(row_turn_advantages),
            "mean_reward": _mean(row_turn_rewards),
            "mean_v_target": _mean(row_v_targets),
            "mean_q_target": _mean(row_q_targets),
            "mean_td_error": _mean(row_td_errors),
            "clipped_targets": clipped_targets,
        }


__all__ = ["ARQPPOAdvantage", "ARQTurnTargets", "compute_arq_turn_targets", "normalize_turn_advantages"]

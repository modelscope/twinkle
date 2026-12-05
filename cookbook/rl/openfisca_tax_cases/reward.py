"""Reward adapters for the OpenFisca environment."""

from __future__ import annotations

from typing import Any, Dict, List


class EnvironmentReward:
    """Expose the environment's terminal score as an ORM column."""

    def __call__(self, trajectories: List[Dict[str, Any]]) -> List[float]:
        scores: List[float] = []
        for trajectory in trajectories:
            rewards = trajectory.get('rewards') or {}
            scores.append(float(rewards.get('env') or 0.0))
        return scores

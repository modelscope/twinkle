# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Tinker-specific checkpoint and training-run managers.

Uses ``tinker.types`` models for response construction.
"""
from tinker import types as tinker_types
from typing import Any

from twinkle_server.checkpoint.checkpoint_manager import BaseCheckpointManager
from twinkle_server.checkpoint.training_run_manager import BaseTrainingRunManager


def _tinker_checkpoint(data: dict[str, Any]) -> tinker_types.Checkpoint:
    fields = data.copy()
    fields['tinker_path'] = fields.pop('twinkle_path')
    return tinker_types.Checkpoint(**fields)


class TinkerTrainingRunManager(BaseTrainingRunManager):
    """Tinker-specific training run manager using tinker.types models."""

    def _parse_training_run(self, data: dict[str, Any]) -> tinker_types.TrainingRun:
        fields = data.copy()
        fields.pop('save_dir', None)
        for field in ('last_checkpoint', 'last_sampler_checkpoint'):
            if fields.get(field) is not None:
                fields[field] = _tinker_checkpoint(fields[field])
        return tinker_types.TrainingRun(**fields)

    def _create_training_runs_response(self, runs: list[tinker_types.TrainingRun], limit: int, offset: int,
                                       total: int) -> tinker_types.TrainingRunsResponse:
        return tinker_types.TrainingRunsResponse(
            training_runs=runs, cursor=tinker_types.Cursor(limit=limit, offset=offset, total_count=total))


class TinkerCheckpointManager(BaseCheckpointManager):
    """Tinker-specific checkpoint manager using tinker.types models."""

    _parse_checkpoint = staticmethod(_tinker_checkpoint)

    def _create_checkpoints_response(
            self, checkpoints: list[tinker_types.Checkpoint]) -> tinker_types.CheckpointsListResponse:
        return tinker_types.CheckpointsListResponse(checkpoints=checkpoints, cursor=None)

    def _create_weights_info(self, run_info: dict[str, Any]) -> tinker_types.WeightsInfoResponse:
        return tinker_types.WeightsInfoResponse(**run_info)

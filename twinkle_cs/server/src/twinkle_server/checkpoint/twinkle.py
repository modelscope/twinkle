# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Twinkle-specific checkpoint and training-run managers.

Uses ``twinkle.protocol.types.training`` models for all serialization and response construction.
"""
from typing import Any

from twinkle.protocol.types.training import (Checkpoint, CheckpointsListResponse, Cursor, TrainingRun,
                                            TrainingRunsResponse, WeightsInfoResponse)
from twinkle_server.checkpoint.checkpoint_manager import BaseCheckpointManager
from twinkle_server.checkpoint.paths import validate_ownership
from twinkle_server.checkpoint.training_run_manager import BaseTrainingRunManager


class TwinkleTrainingRunManager(BaseTrainingRunManager):
    """Twinkle-specific training run manager."""

    def _parse_training_run(self, data: dict[str, Any]) -> TrainingRun:
        return TrainingRun(**data)

    def _create_training_runs_response(self, runs: list[TrainingRun], limit: int, offset: int,
                                       total: int) -> TrainingRunsResponse:
        return TrainingRunsResponse(training_runs=runs, cursor=Cursor(limit=limit, offset=offset, total_count=total))

    def get_with_permission(self, model_id: str) -> TrainingRun | None:
        run = self.get(model_id)
        if run and validate_ownership(self.token, run.model_owner):
            return run
        return None


class TwinkleCheckpointManager(BaseCheckpointManager):
    """Twinkle-specific checkpoint manager."""

    def _parse_checkpoint(self, data: dict[str, Any]) -> Checkpoint:
        return Checkpoint(**data)

    def _create_checkpoints_response(self, checkpoints: list[Checkpoint]) -> CheckpointsListResponse:
        return CheckpointsListResponse(checkpoints=checkpoints, cursor=None)

    def _create_weights_info(self, run_info: dict[str, Any]) -> WeightsInfoResponse:
        return WeightsInfoResponse(
            training_run_id=run_info.get('training_run_id', ''),
            base_model=run_info.get('base_model', ''),
            model_owner=run_info.get('model_owner', ''),
            is_lora=run_info.get('is_lora', False),
            lora_rank=run_info.get('lora_rank'),
        )

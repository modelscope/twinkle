# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared checkpoint storage."""

from .checkpoint_manager import CheckpointManager
from .paths import validate_user_path
from .training_run_manager import TrainingRunManager

__all__ = [
    'CheckpointManager',
    'TrainingRunManager',
    'create_checkpoint_manager',
    'validate_user_path',
]


def create_checkpoint_manager(token: str) -> CheckpointManager:
    return CheckpointManager(token, TrainingRunManager(token))

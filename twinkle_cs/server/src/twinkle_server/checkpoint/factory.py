# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Factory functions for creating checkpoint and training-run manager instances.

Use these functions as the entry point rather than instantiating managers directly:

    from twinkle_server.checkpoint import (
        create_checkpoint_manager,
        create_training_run_manager,
    )

Import each protocol adapter on demand so native callers do not load the Tinker SDK.
"""


def create_training_run_manager(token: str, client_type: str = 'twinkle'):
    """Create a TrainingRunManager for the given token.

    Args:
        token: User authentication token.
        client_type: 'tinker' or 'twinkle' (default 'twinkle').
    """
    if client_type == 'tinker':
        from .tinker import TinkerTrainingRunManager
        return TinkerTrainingRunManager(token)
    from .twinkle import TwinkleTrainingRunManager
    return TwinkleTrainingRunManager(token)


def create_checkpoint_manager(token: str, client_type: str = 'twinkle'):
    """Create a CheckpointManager for the given token.

    Args:
        token: User authentication token.
        client_type: 'tinker' or 'twinkle' (default 'twinkle').
    """
    run_manager = create_training_run_manager(token, client_type)
    if client_type == 'tinker':
        from .tinker import TinkerCheckpointManager
        return TinkerCheckpointManager(token, run_manager)
    from .twinkle import TwinkleCheckpointManager
    return TwinkleCheckpointManager(token, run_manager)

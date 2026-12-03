# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint dispatch for managed training backends."""

from typing import Literal

from twinkle import remote_function


class CheckpointIOMixin:

    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, wait_for_all=True, timeout=3600)
    def checkpoint_io(self, operation: Literal['save', 'load', 'resume_from_checkpoint'], *args, **kwargs):
        """Keep the checkpoint directory owned until all ranks stop using it."""
        return getattr(self, operation)(*args, **kwargs)

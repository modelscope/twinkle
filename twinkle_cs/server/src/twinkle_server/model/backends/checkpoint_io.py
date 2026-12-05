# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint dispatch for managed training backends."""

from typing import Literal

from twinkle import remote_function


class CheckpointIOMixin:

    def checkpoint_io(self, operation: Literal['save', 'load', 'resume_from_checkpoint'], *args, **kwargs):
        from twinkle.infra._ray.ray_helper import LazyCollect

        call = self._dispatch_checkpoint(operation, *args, **kwargs)
        if not isinstance(call, LazyCollect):
            return call
        try:
            return call.result()
        except Exception:
            # Other ranks may still be using the checkpoint directory.
            call.wait()
            raise

    @remote_function(dispatch='all', collect='first', lazy_collect=True, timeout=3600)
    def _dispatch_checkpoint(self, operation, *args, **kwargs):
        return getattr(self, operation)(*args, **kwargs)

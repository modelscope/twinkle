# Copyright (c) ModelScope Contributors. All rights reserved.
from pathlib import Path
from twinkle_server.checkpoint.scratch import pin_checkpoint_scratch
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
    def _dispatch_checkpoint(self, operation, *args, _checkpoint_scratch: Path | None = None, **kwargs):
        if _checkpoint_scratch is not None:
            with pin_checkpoint_scratch(_checkpoint_scratch):
                return getattr(self, operation)(*args, **kwargs)
        return getattr(self, operation)(*args, **kwargs)

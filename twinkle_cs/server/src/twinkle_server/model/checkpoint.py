# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint file I/O shared by the Twinkle and Tinker protocols."""

import asyncio
import errno
import os
from uuid import uuid4

from twinkle_server.checkpoint.checkpoint_manager import await_checkpoint_io, hold_checkpoint_for_read
from twinkle_server.model.backends.checkpoint_io import prefetch_checkpoints
from twinkle_server.task_queue.types import checkpoint_execution
from twinkle_server.telemetry.tracing import traced_operation


async def save_checkpoint_weights(self, *, name: str, output_dir: str, **kwargs):
    with traced_operation("checkpoint.write"):
        save = self.call_backend(self.model.save, name=name, output_dir=output_dir, **kwargs)
        return await await_checkpoint_io(asyncio.create_task(save))


async def _prefetch_for_restore(owner, source, restore_id, load_optimizer):
    with traced_operation("checkpoint.prefetch"):
        ranks = await owner.call_backend(
            owner.model.prefetch_server_checkpoint, checkpoint_dir=os.fspath(source), restore_id=restore_id)
    with traced_operation("checkpoint.read"):
        refs = []
        try:
            refs.extend(prefetch_checkpoints(ranks, shared_dir=os.fspath(source), load_optimizer=load_optimizer))
        finally:
            results = await asyncio.gather(*refs, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def restore_checkpoint_weights(self, *, checkpoint_dir, resume, fallback, load_optimizer=True, **kwargs):
    if checkpoint_dir is None:
        return await fallback(fence_on_error=True)

    async with hold_checkpoint_for_read(checkpoint_dir) as source:
        execution = checkpoint_execution.get()
        if execution is None or not execution.prefetch_restore:
            return await await_checkpoint_io(asyncio.create_task(fallback(fence_on_error=True)))
        restore_id = uuid4().hex
        transfer = _prefetch_for_restore(self, source, restore_id, load_optimizer)
        try:
            await await_checkpoint_io(asyncio.create_task(transfer))
        except OSError as exc:
            # Weight-only loads previously read directly from shared storage. Allow
            # that path when a rank cannot fit the optional local copy.
            cause = getattr(exc, "cause", exc)  # RayTaskError preserves the rank exception.
            if load_optimizer or cause.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            return await await_checkpoint_io(asyncio.create_task(fallback(fence_on_error=True)))
    with traced_operation("checkpoint.apply"):
        return await self.call_backend(
            self.model.restore_server_checkpoint,
            fence_on_error=True,
            restore_id=restore_id,
            resume=resume,
            load_optimizer=load_optimizer,
            **kwargs,
        )

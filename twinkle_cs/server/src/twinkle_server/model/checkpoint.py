# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint file I/O shared by the Twinkle and Tinker protocols."""

import asyncio
import errno
import os
from functools import partial
from uuid import uuid4

from twinkle.utils.logger import get_logger
from twinkle_server.checkpoint.checkpoint_manager import await_checkpoint_io, hold_checkpoint_for_read
from twinkle_server.model.backends.checkpoint_io import copy_rank_checkpoints, prefetch_checkpoints
from twinkle_server.task_queue.types import checkpoint_execution
from twinkle_server.telemetry.tracing import traced_operation


async def _transfer_checkpoint(owner, method, transfer, *, dispatch_span, io_span, **kwargs):
    with traced_operation(dispatch_span):
        ranks = await owner.call_backend(method, **kwargs)
    with traced_operation(io_span):
        refs = []
        try:
            refs.extend(transfer(ranks))
        finally:
            results = await asyncio.gather(*refs, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def save_checkpoint_weights(self, *, name: str, output_dir: str, **kwargs):
    execution = checkpoint_execution.get()
    if execution is None or execution.staged_kind is None:
        save = self.call_backend(self.model.save, name=name, output_dir=output_dir, **kwargs)
        return await await_checkpoint_io(asyncio.create_task(save))

    async def stage_and_copy():
        try:
            await _transfer_checkpoint(
                self,
                self.model.stage_server_checkpoint,
                partial(copy_rank_checkpoints, name=name, shared_dir=output_dir),
                dispatch_span="checkpoint.stage",
                io_span="checkpoint.write",
                name=name,
                checkpoint_kind=execution.staged_kind,
                stage_id=output_dir,
                **kwargs,
            )
        except Exception:
            # A failed rank can prevent collection of the successful ranks' local paths.
            try:
                await self.call_backend(
                    self.model.discard_staged_checkpoint, checkpoint_kind=execution.staged_kind, stage_id=output_dir)
            except Exception:
                get_logger().exception("Failed to discard staged checkpoint %s", name)
            raise

    await await_checkpoint_io(asyncio.create_task(stage_and_copy()))
    return os.path.join(output_dir, name)


async def restore_checkpoint_weights(self, *, checkpoint_dir, resume, fallback, load_optimizer=True, **kwargs):
    if checkpoint_dir is None:
        return await fallback(fence_on_error=True)

    async with hold_checkpoint_for_read(checkpoint_dir) as source:
        execution = checkpoint_execution.get()
        if execution is None or execution.staged_kind is None:
            return await await_checkpoint_io(asyncio.create_task(fallback(fence_on_error=True)))
        restore_id = uuid4().hex
        transfer = _transfer_checkpoint(
            self,
            self.model.prefetch_server_checkpoint,
            partial(prefetch_checkpoints, shared_dir=os.fspath(source), load_optimizer=load_optimizer),
            dispatch_span="checkpoint.prefetch",
            io_span="checkpoint.read",
            checkpoint_dir=os.fspath(source),
            restore_id=restore_id,
        )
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

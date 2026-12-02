# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint file I/O shared by the Twinkle and Tinker protocols."""
import asyncio
import os
from uuid import uuid4

from twinkle_server.task_queue.types import checkpoint_execution
from twinkle_server.telemetry.tracing import traced_operation


async def _await_rank_io(refs):
    import ray

    pending = asyncio.gather(*refs, return_exceptions=True)
    try:
        results = await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Drain all CPU I/O before the staged directories can be released.
        for ref in refs:
            ray.cancel(ref)
        await pending
        raise
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def save_checkpoint_weights(self, *, name: str, output_dir: str, **kwargs):
    execution = checkpoint_execution.get()
    if execution is None:
        return await self.call_backend(self.model.save, name=name, output_dir=output_dir, **kwargs)

    with traced_operation('checkpoint.stage'):
        receipts = await self.call_backend(self.model.stage_server_checkpoint, name=name, output_dir=output_dir, **kwargs)
    execution.start_io()
    with traced_operation('checkpoint.write'):
        await _await_rank_io([receipt['write'] for receipt in receipts])
    return os.path.join(output_dir, name)


async def restore_checkpoint_weights(self, *, checkpoint_dir, resume, fallback, **kwargs):
    execution = checkpoint_execution.get()
    if execution is None:
        return await fallback()

    restore_id = uuid4().hex
    # Resolve the published version once. A new save with the same name must
    # not change which files the different ranks read during this restore.
    checkpoint_dir = os.path.realpath(checkpoint_dir)
    receipts = await self.call_backend(
        self.model.prefetch_server_checkpoint, checkpoint_dir=checkpoint_dir, restore_id=restore_id)
    execution.start_io()
    with traced_operation('checkpoint.read'):
        await _await_rank_io([receipt['read'] for receipt in receipts])
    execution.applying = True
    with traced_operation('checkpoint.apply'):
        return await self.call_backend(
            self.model.restore_server_checkpoint, restore_id=restore_id, resume=resume, **kwargs)

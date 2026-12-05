# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint file I/O shared by the Twinkle and Tinker protocols."""

import asyncio
import shutil
import tempfile
from pathlib import Path

from twinkle_server.checkpoint.checkpoint_manager import await_checkpoint_io, hold_checkpoint_for_read
from twinkle_server.task_queue.types import checkpoint_execution
from twinkle_server.telemetry.tracing import traced_operation


async def save_checkpoint_weights(self, *, name: str, output_dir: str, **kwargs):
    with traced_operation("checkpoint.write"):
        return await self.call_backend(
            self.model.checkpoint_io, 'save', name=name, output_dir=output_dir, wait_on_cancel=True, **kwargs)


def training_snapshot_ready(service, save_optimizer):
    execution = checkpoint_execution.get()
    if execution is not None and save_optimizer and service.node_local_checkpoints:
        return execution.io_started.set
    return None


async def resolve_checkpoint_load_path(manager, path):
    with traced_operation("checkpoint.resolve"):
        return await asyncio.to_thread(manager.resolve_load_path, path)


async def restore_checkpoint_weights(self, operation, *args, managed_directory, **kwargs):
    async def apply():
        with traced_operation("checkpoint.apply"):
            return await self.call_backend(
                self.model.checkpoint_io, operation, *args, wait_on_cancel=True, fence_on_error=True, **kwargs)

    if managed_directory is None:
        return await apply()

    execution = checkpoint_execution.get()
    if execution is not None and self.node_local_checkpoints:
        # Only colocated Megatron ranks can all read this replica's local copy.
        # The checkpoint owns its adapter lane while NAS I/O runs independently.
        execution.io_started.set()
        with tempfile.TemporaryDirectory(prefix='twinkle-restore-') as scratch:
            local = Path(scratch, Path(managed_directory).name)
            async with hold_checkpoint_for_read(managed_directory) as source:
                with traced_operation("checkpoint.read"):
                    copy = asyncio.create_task(asyncio.to_thread(shutil.copytree, source, local))
                    await await_checkpoint_io(copy)
            if operation == 'load':
                kwargs['output_dir'] = scratch
            else:
                args = (str(local), *args[1:])
            return await apply()

    async with hold_checkpoint_for_read(managed_directory):
        return await apply()

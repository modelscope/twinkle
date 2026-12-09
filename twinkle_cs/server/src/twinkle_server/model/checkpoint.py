# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import shutil
from contextlib import AsyncExitStack
from pathlib import Path
from twinkle_server.checkpoint.checkpoint_manager import checkpoint_scratch, hold_checkpoint_for_read, run_checkpoint_io
from twinkle_server.checkpoint.scratch import finish_scratch_write
from twinkle_server.task_queue.types import checkpoint_execution
from twinkle_server.telemetry.tracing import traced_operation


async def save_checkpoint_weights(self, *, name: str, output_dir: str, scratch: Path | None = None, **kwargs):
    if scratch is not None:
        kwargs['_checkpoint_scratch'] = scratch
    with traced_operation('checkpoint.write'):
        return await self.call_backend(
            self.model.checkpoint_io, 'save', name=name, output_dir=output_dir, wait_on_cancel=True, **kwargs)


def allow_checkpoint_peer_compute(service, save_optimizer):
    execution = checkpoint_execution.get()
    if execution is not None and save_optimizer and service.node_local_checkpoints:
        return execution.io_started.set
    return None


async def resolve_checkpoint_load_path(manager, path):
    with traced_operation('checkpoint.resolve'):
        return await asyncio.to_thread(manager.resolve_load_path, path)


def _checkpoint_size(source: Path) -> int:
    return sum(path.stat().st_size for path in source.rglob('*') if path.is_file())


async def restore_checkpoint_weights(self, operation, *args, managed_directory, **kwargs):

    async def apply():
        with traced_operation('checkpoint.apply'):
            return await self.call_backend(
                self.model.checkpoint_io, operation, *args, wait_on_cancel=True, fence_on_error=True, **kwargs)

    if managed_directory is None:
        return await apply()

    execution = checkpoint_execution.get()
    if execution is not None and self.node_local_checkpoints:
        # Only colocated Megatron ranks can all read this replica's local copy.
        # The checkpoint owns its adapter lane while NAS I/O runs independently.
        execution.io_started.set()
        async with AsyncExitStack() as resources:
            async with hold_checkpoint_for_read(managed_directory) as source:
                size = await run_checkpoint_io(_checkpoint_size, source)
                scratch = await resources.enter_async_context(checkpoint_scratch(size))
                local = scratch / Path(managed_directory).name
                with traced_operation('checkpoint.read'):
                    await run_checkpoint_io(shutil.copytree, source, local)
            await run_checkpoint_io(finish_scratch_write, scratch)
            kwargs['_checkpoint_scratch'] = scratch
            if operation == 'load':
                kwargs['output_dir'] = str(scratch)
            else:
                args = (str(local), *args[1:])
            return await apply()

    async with hold_checkpoint_for_read(managed_directory):
        return await apply()

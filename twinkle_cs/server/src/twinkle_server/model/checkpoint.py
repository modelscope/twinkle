# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint file I/O shared by the Twinkle and Tinker protocols."""

from twinkle_server.checkpoint.checkpoint_manager import hold_checkpoint_for_read
from twinkle_server.telemetry.tracing import traced_operation


async def save_checkpoint_weights(self, *, name: str, output_dir: str, **kwargs):
    with traced_operation("checkpoint.write"):
        return await self.call_backend(
            self.model.checkpoint_io, 'save', name=name, output_dir=output_dir, wait_on_cancel=True, **kwargs)


async def restore_checkpoint_weights(self, operation, *args, managed_directory, **kwargs):
    async def apply():
        with traced_operation("checkpoint.apply"):
            return await self.call_backend(
                self.model.checkpoint_io, operation, *args, wait_on_cancel=True, fence_on_error=True, **kwargs)

    if managed_directory is None:
        return await apply()
    async with hold_checkpoint_for_read(managed_directory):
        return await apply()

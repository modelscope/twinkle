# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from twinkle_server.checkpoint import TrainingRunManager, create_checkpoint_manager
from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError
from twinkle_server.lifecycle.poll_config import long_poll_window, retrieve_poll_interval
from typing import Any

# Deliberately local: this layer works on canonical records and must not import the
# protocol models (see test_gateway_services_do_not_import_protocol_models).
_TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled'})


@dataclass(frozen=True, slots=True)
class FuturePollResult:
    record: dict[str, Any] | None
    timed_out: bool


async def poll_future(
    state: Any,
    request_id: str,
    *,
    after_progress: int | None = None,
    owner_token: str | None = None,
) -> FuturePollResult:
    """Long-poll one canonical future record without constructing wire responses."""
    deadline = asyncio.get_running_loop().time() + long_poll_window()
    interval = retrieve_poll_interval()
    watch = getattr(state, 'watch_future', None)
    with watch(request_id) if watch is not None else nullcontext() as changed:
        while True:
            # Clear before GET so a concurrent completion cannot be lost between GET and wait.
            if changed is not None:
                changed.clear()
            record = await state.get_future(request_id)
            if record is not None:
                if owner_token is not None and record.get('owner_token') not in (None, owner_token):
                    raise ResourceNotFoundError('Unknown future')
                if record.get('status') in _TERMINAL_STATUSES:
                    return FuturePollResult(record=record, timed_out=False)
                if after_progress is not None and (record.get('progress') or {}).get('sequence', 0) > after_progress:
                    return FuturePollResult(record=record, timed_out=False)
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return FuturePollResult(record=record, timed_out=True)
            delay = min(interval, remaining)
            if changed is None:
                await asyncio.sleep(delay)
            else:
                try:
                    async with asyncio.timeout(delay):
                        await changed.wait()
                except TimeoutError:
                    pass  # Lost notification or older writer. Re-read at the usual interval.


def delete_checkpoint(token: str, run_id: str, checkpoint_id: str, *, missing_ok: bool = False) -> bool:
    manager = create_checkpoint_manager(token)
    if missing_ok:
        if TrainingRunManager(token).get_with_permission(run_id) is None:
            raise ResourceNotFoundError('Training run not found or access denied')
        kind, _, name = checkpoint_id.partition('/')
        if kind not in ('weights', 'sampler_weights') or not name or name == '.' or '/' in name:
            raise RequestRejectedError('Expected a named checkpoint path')
    if manager.delete(run_id, checkpoint_id):
        return True
    if missing_ok:
        # Check the path itself: an unreadable checkpoint or a dangling link is not an absent file.
        try:
            manager.get_ckpt_dir(run_id, checkpoint_id).lstat()
        except FileNotFoundError:
            return True
    return False

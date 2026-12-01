# Copyright (c) ModelScope Contributors. All rights reserved.
"""Gateway use cases that do real assembly or control flow.

What is *not* here is the point: ``create_session`` / ``touch_session`` were one-line
forwards to ``state``, so "is it in this file?" told a reader nothing. Now the file holds
only the long-poll loop and the five checkpoint use cases, which wire up
``create_*_manager(token, client_type)`` -- i.e. things a handler cannot express in one
line. The four handlers that call ``self.state`` directly (``get_capacity_info``,
``cancel_future``, ``get_cleanup_stats``, ``get_model_metadata``) deliberately stay
direct: wrapping them for symmetry would add forwarding, not structure.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from twinkle_server.checkpoint import create_checkpoint_manager, create_training_run_manager
from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError
from twinkle_server.lifecycle.poll_config import long_poll_window, retrieve_poll_interval

# Deliberately local: this layer works on canonical records and must not import the
# protocol models (see test_gateway_services_do_not_import_protocol_models).
_TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled'})


@dataclass(frozen=True, slots=True)
class FuturePollResult:
    record: dict[str, Any] | None
    timed_out: bool


async def poll_future(
    state: Any, request_id: str, *, after_progress: int | None = None, owner_token: str | None = None,
) -> FuturePollResult:
    """Long-poll one canonical future record without constructing wire responses."""
    deadline = asyncio.get_running_loop().time() + long_poll_window()
    interval = retrieve_poll_interval()
    record = None
    while True:
        record = await state.get_future(request_id)
        if record is not None:
            if owner_token is not None and record.get('owner_token') not in (None, owner_token):
                raise ResourceNotFoundError('Unknown future')
            if record.get('status') in _TERMINAL_STATUSES:
                return FuturePollResult(record=record, timed_out=False)
            if after_progress is not None and (record.get('progress') or {}).get('sequence', 0) > after_progress:
                return FuturePollResult(record=record, timed_out=False)
        if asyncio.get_running_loop().time() >= deadline:
            return FuturePollResult(record=record, timed_out=True)
        await asyncio.sleep(interval)


def list_training_runs(token: str, client_type: str, *, limit: int, offset: int) -> Any:
    return create_training_run_manager(token, client_type=client_type).list_runs(limit=limit, offset=offset)


def get_training_run(token: str, client_type: str, run_id: str, *, check_permission: bool = False) -> Any | None:
    manager = create_training_run_manager(token, client_type=client_type)
    if check_permission and hasattr(manager, 'get_with_permission'):
        return manager.get_with_permission(run_id)
    return manager.get(run_id)


def list_checkpoints(token: str, client_type: str, run_id: str) -> Any | None:
    return create_checkpoint_manager(token, client_type=client_type).list_checkpoints(run_id)


def delete_checkpoint(token: str, client_type: str, run_id: str, checkpoint_id: str, *,
                      missing_ok: bool = False) -> bool:
    manager = create_checkpoint_manager(token, client_type=client_type)
    if missing_ok:
        if get_training_run(token, client_type, run_id, check_permission=True) is None:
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


def get_weights_info(token: str, client_type: str, path: str) -> Any | None:
    return create_checkpoint_manager(token, client_type=client_type).get_weights_info(path)

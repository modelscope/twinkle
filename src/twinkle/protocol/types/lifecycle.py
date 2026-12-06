# Copyright (c) ModelScope Contributors. All rights reserved.
"""The request-lifecycle wire model; a public-contract carrier imported across packages, so it
intentionally carries no underscore prefix (see the naming rulings in ``base.py``).
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from .base import ResponseModel, StrictRequest
from .errors import ErrorPayload, QueueState


class TaskStatus(StrEnum):
    """Canonical task states shared by the wire envelope and server execution."""

    PENDING = 'pending'
    QUEUED = 'queued'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


TERMINAL_STATUSES = frozenset({TaskStatus.COMPLETED.value, TaskStatus.FAILED.value, TaskStatus.CANCELLED.value})


class RetrieveFutureRequest(StrictRequest):
    """Long-poll for a terminal task or progress newer than the optional cursor."""

    request_id: str
    after_progress: int | None = Field(default=None, ge=0)


class CancelRequest(StrictRequest):
    """Body of ``POST /twinkle/cancel``: best-effort cancel of a not-yet-started task.

    Strict base: unknown fields fail loudly.
    """

    request_id: str


class CancelResponse(ResponseModel):
    """Reply to ``POST /twinkle/cancel``.

    ``cancelled`` is True only when the task ends in the terminal ``cancelled`` state; ``state``
    is its status afterwards. A running or already-terminal task is never interrupted.
    """

    cancelled: bool
    state: str


class UploadProgress(ResponseModel):
    """Latest upload snapshot. Transfer bytes can be lower than committed bytes after deduplication."""

    sequence: int
    stage: Literal['preparing', 'uploading', 'batch_committed', 'batch_failed']
    uploaded_bytes: int = 0
    total_bytes: int | None = None
    committed_bytes: int = 0


class TaskEnvelope(ResponseModel):
    """The one lifecycle reply, shared by submit and retrieve: success in ``result``, failure in
    ``error`` -- both endpoints fill the same field for the same meaning.

    ``result`` is ``Optional[Any]``; the client deserializes to the concrete model once it holds
    a terminal envelope. ``request_id`` is the only correlation key (no ``model_id``).
    """

    request_id: str
    status: TaskStatus
    result: Any | None = None  # set iff status == 'completed'
    error: ErrorPayload | None = None  # set iff status == 'failed'
    queue_state: QueueState | None = None
    queue_state_reason: str | None = None
    progress: UploadProgress | None = None
    execution_finished: bool | None = None  # tracked backend work has stopped

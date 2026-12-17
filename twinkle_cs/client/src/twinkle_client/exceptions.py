# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import requests
from typing import Any, Optional

from twinkle.protocol.types.errors import ErrorCategory


class TwinkleClientValidationError(ValueError):
    """A caller argument could not be placed in the request model, in-process.

    Distinct from ``pydantic.ValidationError``, which reports a *field* that failed
    validation. This one is raised **before** the model is constructed, when an
    argument has no field to go into at all -- so it cannot be expressed as a field
    error. Either way no HTTP request is sent.

    A ``ValueError`` subclass so callers already catching ``ValueError`` around request
    construction keep working.
    """


class TwinkleHTTPError(requests.HTTPError):
    """An HTTP 4xx/5xx (other than 410) from a twinkle endpoint; a ``requests.HTTPError`` subclass.

    ``error_code`` / ``category`` come from the server's structured error body when
    present; ``category`` uses the lowercase :class:`ErrorCategory` wire value.
    """

    def __init__(
        self,
        *args: Any,
        status_code: int | None = None,
        error_code: int | None = None,
        category: str = ErrorCategory.Unknown.value,
        request_id: str | None = None,
        details: list[dict[str, Any]] | None = None,
        traceback: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.status_code = status_code
        self.error_code = error_code
        self.category = category
        self.request_id = request_id
        self.details = details
        self.traceback = traceback


class TaskFailedError(Exception):
    """A task reached the ``failed`` terminal state (delivered over HTTP 200).

    Deliberately NOT a ``requests.HTTPError``: the HTTP call succeeded; the task failed.
    """

    def __init__(
        self,
        error: str,
        *,
        category: str,
        request_id: str,
        error_code: int | None = None,
        details: list[dict[str, Any]] | None = None,
        traceback: str | None = None,
    ) -> None:
        super().__init__(error)
        self.error = error
        self.category = category
        self.request_id = request_id
        self.error_code = error_code
        self.details = details
        self.traceback = traceback


class TaskCancelledError(Exception):
    """A task was cancelled before it started running (delivered over HTTP 200);
    not a ``requests.HTTPError``."""

    def __init__(
        self,
        error: str,
        *,
        request_id: str,
        error_code: int | None = None,
    ) -> None:
        super().__init__(error)
        self.error = error
        self.request_id = request_id
        self.error_code = error_code


class TaskWaitTimeoutError(Exception):
    """The client stopped polling after ``total_timeout`` seconds; the server still
    guarantees the task reaches a terminal state."""

    def __init__(self, *, request_id: str, waited: float) -> None:
        super().__init__(f'Timed out after {waited:.1f}s waiting for task {request_id}')
        self.request_id = request_id
        self.waited = waited


class TaskRecordLostError(Exception):
    """Retrieve returned 404 for a whole run of consecutive attempts: a state-layer
    problem (Redis blip, actor restart), not a slow task."""

    def __init__(self, *, request_id: str) -> None:
        super().__init__(f'Task record for {request_id} was not found after repeated retries')
        self.request_id = request_id

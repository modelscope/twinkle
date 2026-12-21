# Copyright (c) ModelScope Contributors. All rights reserved.
"""Server exceptions and signals from backend workers.

``TwinkleServerError`` carries an HTTP status and category for structured responses.
"""

from __future__ import annotations

from typing import Literal

from twinkle.protocol.types.errors import ErrorCategory


class TwinkleServerError(Exception):
    """Base class for all Twinkle Server exceptions.

    ``error_code`` / ``category`` are class-level defaults a subclass overrides; an
    instance may also override them via keyword to avoid a subclass per status code.
    """

    error_code: int = 500
    category: ErrorCategory = ErrorCategory.Server

    def __init__(
        self,
        message: str = '',
        *,
        error_code: int | None = None,
        category: ErrorCategory | None = None,
    ) -> None:
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if category is not None:
            self.category = category


class StateBackendError(TwinkleServerError):
    """State backend operation failed (connection lost, timeout, data serialization error, etc.)."""

    error_code = 500
    category = ErrorCategory.Server


class ConfigError(TwinkleServerError):
    """Invalid value for a known, parseable config field (outside the permitted set)."""

    error_code = 500
    category = ErrorCategory.Server

    def __init__(
        self,
        field: str,
        value: object,
        allowed: list[str] | tuple[str, ...] | None = None,
        message: str | None = None,
    ) -> None:
        self.field = field
        self.value = value
        self.allowed = list(allowed) if allowed is not None else None
        if message is None:
            allowed_part = f', allowed: {self.allowed}' if self.allowed is not None else ''
            message = f'Invalid value for {field}: {value!r}{allowed_part}'
        super().__init__(message)


class ConfigParseError(TwinkleServerError):
    """Configuration source could not be parsed (malformed YAML); distinct from
    ValidationError (rule violation) and FileNotFoundError (unreadable source)."""

    error_code = 500
    category = ErrorCategory.Server


class ResourceExhaustedError(TwinkleServerError):
    """Resource exhausted — queue full, insufficient memory, connection pool exhausted, etc."""

    error_code = 503
    category = ErrorCategory.Server


class CheckpointScratchUnavailableError(ResourceExhaustedError):
    """The node cannot admit a checkpoint write on its local scratch filesystem."""


class EndpointUnavailableError(TwinkleServerError):
    """The endpoint is not implemented by this deployment's backend."""

    error_code = 501
    category = ErrorCategory.Server


class MissingGradientsError(TwinkleServerError):
    """An optimizer step reached the worker without accumulated gradients."""

    error_code = 400
    category = ErrorCategory.User

    def __init__(self, message: str, *, seq_id: int | None = None) -> None:
        super().__init__(message)
        self.seq_id = seq_id


class RequestRejectedError(TwinkleServerError):
    """Rejectable from the request body, deployment config and loaded schema alone:
    returned with a real HTTP status and writes NO future record. Default 400/User;
    subclasses pin specific status codes."""

    error_code = 400
    category = ErrorCategory.User


class TrainModeMismatchError(RequestRejectedError):
    """The request's train mode does not match the deployment's (LoRA vs full)."""

    error_code = 400
    category = ErrorCategory.User


class InputTokensExceededError(RequestRejectedError):
    """The request's input token count exceeds ``max_input_tokens``."""

    error_code = 422
    category = ErrorCategory.User


class BatchSizeError(RequestRejectedError):
    """Batch size is incompatible with the data world size (too small / not a multiple)."""

    error_code = 422
    category = ErrorCategory.User


class RateLimitExceededError(RequestRejectedError):
    """The request or token rate exceeds the configured limit."""

    error_code = 429
    category = ErrorCategory.User


class ResourceQuotaExceededError(RequestRejectedError):
    """The caller exhausted a configured per-token resource quota."""

    error_code = 429
    category = ErrorCategory.User


class ResourceNotFoundError(RequestRejectedError):
    """A well-formed request names an absent or expiring resource: 404, not 400.
    Raised (never ``assert``-ed) so the check survives ``python -O``."""

    error_code = 404
    category = ErrorCategory.User


class FullModeBusyError(RequestRejectedError):
    """Full-parameter training rewrites shared base-model weights, so a deployment
    hosts only one training task at a time; a second tenant gets a 409."""

    error_code = 409
    category = ErrorCategory.User

    def __init__(self, current_holder: str) -> None:
        self.current_holder = current_holder
        super().__init__('This deployment runs in full-parameter (exclusive) mode and is already '
                         f'held by another training task ({current_holder}). Only one full-parameter '
                         'training task is allowed at a time; retry after it is released.')


class TrainingExpiredError(ResourceNotFoundError):
    """The training handle expired and must be recreated before explicit resume."""


class ProtocolMismatchError(RequestRejectedError):
    """The requested client protocol does not match the training handle."""


class ResourceReleaseError(TwinkleServerError, RuntimeError):
    """Owned resource removal failed at a known phase; capacity remains reserved."""

    error_code = 503

    def __init__(self, message: str, *, phase: Literal['worker_death', 'pg_removal']):
        super().__init__(message)
        self.phase = phase


class BackendBusyError(ResourceExhaustedError, RuntimeError):
    """A timed-out backend still owns execution/weight resources on this replica."""


class DistributedTrainingError(RuntimeError):
    """A rank failed during training and the distributed replica cannot safely continue."""

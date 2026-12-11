# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single FutureRecord → TaskEnvelope mapping point: a ``failed`` status always
lands in ``error``, never in ``result``."""
from __future__ import annotations

from twinkle_server.state.models import FutureFailureRecord
from twinkle_server.task_errors import FailureResponse, trim_traceback
from typing import Any

from twinkle.protocol.types.errors import ErrorCategory, ErrorPayload
from twinkle.protocol.types.lifecycle import TaskEnvelope


def error_payload_from_failure(stored: Any, *, request_id: str) -> ErrorPayload:
    """Map one protocol-independent failure record to Twinkle's wire model."""
    failure = FutureFailureRecord.model_validate(stored)
    response = FailureResponse.for_reason(failure.reason_code)
    diagnostic = failure.diagnostic if response.category is ErrorCategory.Server else None
    return ErrorPayload(
        error=failure.message[:1024],
        category=response.category,
        error_code=response.error_code,
        request_id=request_id,
        traceback=trim_traceback(diagnostic) if diagnostic else None,
        details=failure.details,
    )


def envelope_from_record(
    request_id: str,
    record: dict[str, Any] | None,
    *,
    fallback_status: str = 'pending',
) -> TaskEnvelope:
    """Map a stored ``FutureRecord`` dict to the wire ``TaskEnvelope``.

    Failed and cancelled records carry an ``ErrorPayload`` in ``error``, mapped
    from the protocol-independent ``failure`` field. ``completed`` with
    ``result is None`` is a valid success (step / zero_grad / lr_step return
    ``None``), not a failure.
    """
    record = record or {}
    status = record.get('status', fallback_status)
    common = dict(
        queue_state=record.get('queue_state'),
        queue_state_reason=record.get('queue_state_reason'),
        progress=record.get('progress'),
        execution_finished=record.get('execution_finished'),
    )
    if status in ('failed', 'cancelled'):
        return TaskEnvelope(
            request_id=request_id,
            status=status,
            error=error_payload_from_failure(record.get('failure'), request_id=request_id),
            **common,
        )
    return TaskEnvelope(
        request_id=request_id,
        status=status,
        result=record.get('result') if status == 'completed' else None,
        **common,
    )

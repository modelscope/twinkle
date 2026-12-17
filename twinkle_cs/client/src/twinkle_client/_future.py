# Copyright (c) ModelScope Contributors. All rights reserved.
"""Client-side polling via :func:`resolve`; private module, never imported by Twinkle_Server."""
from __future__ import annotations

import logging
import requests
import time
import uuid
from collections.abc import Callable
from typing import Any
from urllib3.util import Timeout

from twinkle.protocol.headers import H_REQUEST_ID
from twinkle.protocol.types.lifecycle import TERMINAL_STATUSES, TaskEnvelope, UploadProgress
from twinkle_client.exceptions import TaskCancelledError, TaskFailedError, TaskRecordLostError, TaskWaitTimeoutError
from twinkle_client.http import ClientTransport
from twinkle_client.http.context import capture_transport

logger = logging.getLogger('twinkle_client')

# Client-side wait budget only, NOT derived from any server timeout; deliberately
# different from the server's execution_timeout fallback.
_DEFAULT_TOTAL_TIMEOUT = 7200.0

# State jitter (Redis blip, actor restart) can hide an in-flight record for one
# long-poll window, so bound-retry 404s before declaring the record lost.
_NOT_FOUND_RETRY_MAX = 3

# 5xx / 408 / connection errors are retried with exponential backoff.
_TRANSPORT_RETRY_MAX = 5


def _retrieve_url(transport: ClientTransport) -> str:
    return transport.url('twinkle/retrieve_future')


def _cancel_url(transport: ClientTransport) -> str:
    return transport.url('twinkle/cancel')


def _best_effort_cancel(request_id: str, transport: ClientTransport) -> None:
    """Best-effort cancel when the caller abandons the wait (e.g. Ctrl-C).

    Never raises; the server only drops not-yet-started tasks.
    """
    try:
        transport.post(_cancel_url(transport), json_data={'request_id': request_id}, timeout=2)
    except BaseException as e:  # noqa: BLE001 - best effort; never mask the interrupt
        logger.debug('[future] best-effort cancel of %s failed: %s', request_id, e)


def _post_retrieve(
    request_id: str,
    transport: ClientTransport,
    *,
    http_request_id: str,
    after_progress: int | None = None,
    deadline: float | None = None,
) -> TaskEnvelope:
    """POST one retrieve and parse the reply; raises ``requests.HTTPError`` on non-2xx."""
    body: dict[str, Any] = {'request_id': request_id}
    if after_progress is not None:
        body['after_progress'] = after_progress
    timeout = {} if deadline is None else {'timeout': Timeout(total=max(0.001, deadline - time.monotonic()))}
    response = transport.post(_retrieve_url(transport), json_data=body, headers={H_REQUEST_ID: http_request_id}, **timeout)
    return TaskEnvelope.model_validate(response.json())


def _status_of(error: requests.HTTPError) -> int | None:
    status = getattr(error, 'status_code', None)
    if status is None and getattr(error, 'response', None) is not None:
        status = error.response.status_code
    return status


def _is_retryable(status: int) -> bool:
    return status == 408 or 500 <= status <= 599


def _log_queue_state(reply: TaskEnvelope) -> None:
    if reply.queue_state and reply.queue_state != 'active':
        logger.info('[future] task %s waiting: queue_state=%s reason=%s', reply.request_id, reply.queue_state,
                    reply.queue_state_reason)


def _unwrap(env: TaskEnvelope, model_cls) -> Any:
    """Turn a terminal TaskEnvelope into a return value or an exception.

    Takes the envelope whole so the submit and retrieve paths cannot pass
    different field subsets (e.g. silently dropping ``error``).
    """
    if env.status == 'failed':
        p = env.error
        raise TaskFailedError(
            p.error,
            category=p.category.value,
            request_id=env.request_id,
            error_code=p.error_code,
            details=p.details,
            traceback=p.traceback,
        )
    if env.status == 'cancelled':
        p = env.error
        raise TaskCancelledError(
            p.error if p is not None else 'Task cancelled',
            request_id=env.request_id,
            error_code=p.error_code if p is not None else None,
        )
    return model_cls.model_validate(env.result) if model_cls is not None else env.result


def resolve(
    submit: TaskEnvelope,
    *,
    model_cls,
    total_timeout: float = _DEFAULT_TOTAL_TIMEOUT,
    transport: ClientTransport | None = None,
    on_progress: Callable[[UploadProgress], None] | None = None,
    on_terminal: Callable[[TaskEnvelope], None] | None = None,
    deadline: float | None = None,
) -> Any:
    """Block until ``submit``'s task reaches a terminal state, then return its result.

    A terminal submit envelope is unwrapped directly with no retrieve request.
    Waiting is delegated to the retrieve long-poll; only transport retries back off.
    A shutdown deadline also bounds the HTTP read and leaves the task running on interruption.
    """
    cursor = 0

    def report_progress(envelope: TaskEnvelope) -> None:
        nonlocal cursor
        progress = envelope.progress
        if on_progress is not None and progress is not None and progress.sequence > cursor:
            cursor = progress.sequence
            on_progress(progress)

    def unwrap(envelope: TaskEnvelope):
        if on_terminal is not None:
            on_terminal(envelope)
        return _unwrap(envelope, model_cls)

    if submit.status in TERMINAL_STATUSES:
        report_progress(submit)
        return unwrap(submit)

    resolved_transport = capture_transport(transport)
    start = time.monotonic()
    bounded = deadline is not None
    stop_at = deadline if deadline is not None else start + total_timeout
    transport_failures = not_found_count = 0
    poll_request_id = uuid.uuid4().hex
    try:
        report_progress(submit)
        while True:
            if time.monotonic() >= stop_at:
                raise TaskWaitTimeoutError(request_id=submit.request_id, waited=max(0, stop_at - start))
            try:
                cursor_args = {} if on_progress is None else {'after_progress': cursor}
                if bounded:
                    cursor_args['deadline'] = stop_at
                reply = _post_retrieve(
                    submit.request_id, resolved_transport, http_request_id=poll_request_id, **cursor_args)
                transport_failures = not_found_count = 0
            except (requests.ConnectionError, requests.Timeout):
                if bounded:
                    raise
                transport_failures += 1
                if transport_failures > _TRANSPORT_RETRY_MAX:
                    raise
                time.sleep(min(2**transport_failures, 30))
                continue
            except requests.HTTPError as e:
                if bounded:
                    raise
                status = _status_of(e)
                if status == 404:
                    not_found_count += 1
                    if not_found_count > _NOT_FOUND_RETRY_MAX:
                        raise TaskRecordLostError(request_id=submit.request_id) from e
                    continue
                if status is None or not _is_retryable(status):
                    raise
                transport_failures += 1
                if transport_failures > _TRANSPORT_RETRY_MAX:
                    raise
                time.sleep(min(2**transport_failures, 30))
                continue
            report_progress(reply)
            if reply.status in TERMINAL_STATUSES:
                return unwrap(reply)
            _log_queue_state(reply)
            poll_request_id = uuid.uuid4().hex
    except (KeyboardInterrupt, SystemExit):
        # Caller abandoned the wait: best-effort ask the server to drop the task if it
        # has not started, then re-raise so the interrupt is never swallowed.
        if not bounded:
            _best_effort_cancel(submit.request_id, resolved_transport)
        raise


def resolve_response(
    response, model_cls, *, transport: ClientTransport | None = None,
    on_progress: Callable[[UploadProgress], None] | None = None,
) -> Any:
    """Resolve a Submit_Endpoint response using the submitter's transport."""
    payload = response.json()
    return resolve(
        TaskEnvelope.model_validate(payload),
        model_cls=model_cls,
        transport=transport,
        # Older servers reject unknown retrieve fields and omit progress in submit replies.
        on_progress=on_progress if 'progress' in payload else None,
    )


def submit_tracked_task(transport, url, body, model_cls, on_outcome_unknown, *, request_id=None, retry_submit=False):
    """Notify the caller only when a submitted task may still be running."""
    try:
        try:
            response = transport.post_model(url, body)
        except requests.ReadTimeout:
            if not retry_submit:
                raise
            # The first POST may have reached the server even if a later retry is rejected.
            on_outcome_unknown(request_id)
            response = transport.post_model(url, body)
    except (requests.ConnectTimeout, requests.exceptions.InvalidHeader, requests.exceptions.InvalidURL,
            requests.exceptions.InvalidSchema, requests.exceptions.MissingSchema):
        raise
    except requests.HTTPError as exc:
        status = _status_of(exc)
        if status is None or status in (408, 499) or status >= 500:
            on_outcome_unknown(request_id)
        raise
    except (requests.RequestException, KeyboardInterrupt, SystemExit):
        on_outcome_unknown(request_id)
        raise

    def record_terminal(envelope):
        if envelope.status == 'failed' and envelope.execution_finished is False:
            on_outcome_unknown(envelope.request_id)

    try:
        submit = TaskEnvelope.model_validate(response.json())
        request_id = submit.request_id
        result = resolve(submit, model_cls=None, transport=transport, on_terminal=record_terminal)
    except (TaskFailedError, TaskCancelledError):
        raise
    except BaseException:
        on_outcome_unknown(request_id)
        raise
    # Response-model validation is local. The remote operation has ended.
    return model_cls.model_validate(result) if model_cls is not None else result

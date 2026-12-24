# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import replace
from ray.exceptions import RayActorError, RayTaskError
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.exceptions import (BackendBusyError, BatchSizeError, CheckpointScratchUnavailableError,
                                       EndpointUnavailableError, FullModeBusyError, InputTokensExceededError,
                                       MissingGradientsError, RateLimitExceededError, RequestRejectedError,
                                       ResourceExhaustedError, ResourceNotFoundError, ResourceQuotaExceededError,
                                       StateBackendError, TrainModeMismatchError, TwinkleServerError)
from twinkle_server.identity import current_tenant_fingerprint
from twinkle_server.state.backend.base import ConcurrencyError
from twinkle_server.state.models import FutureFailureRecord
from twinkle_server.task_queue.backend_gate import BACKEND_TIMEOUT_EXCEPTIONS
from twinkle_server.telemetry.metrics import METERED_TASK_TYPES
from twinkle_server.telemetry.tracing import get_trace_id, set_span_error, traced_operation
from typing import TYPE_CHECKING, Any, Callable

from twinkle.protocol.types.errors import ErrorCategory, QueueState
from twinkle.protocol.types.lifecycle import TaskStatus
from .types import CheckpointExecution, QueuedTask, SamplingTaskResult, checkpoint_execution

if TYPE_CHECKING:
    from twinkle_server.state import ServerState
    from twinkle_server.telemetry.metrics import MetricsRegistry

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


async def _cancel_and_drain(execution: asyncio.Task) -> None:
    if not execution.done() and not execution.cancelling():
        execution.cancel()
    while not execution.done():
        try:
            await asyncio.shield(execution)
        except asyncio.CancelledError:
            continue
        except Exception:
            break
    if not execution.cancelled():
        execution.exception()


def _exception_summary(exc: BaseException) -> str:
    """Build a single-line summary, unwrapping only Ray's transport wrapper.

    A RayTaskError's ``cause`` holds the actionable error; elsewhere ``raise X from e``
    is a deliberate message and must not be replaced by its inner cause.
    """
    cause = None
    if isinstance(exc, RayTaskError):
        cause = getattr(exc, 'cause', None)
        if not isinstance(cause, BaseException):
            cause = exc.__cause__
    if isinstance(cause, BaseException):
        return f'{type(cause).__name__}: {cause}'
    return f'{type(exc).__name__}: {exc}'


def _reason_code_for_server_error(exc: TwinkleServerError) -> str:
    """Map typed execution failures to protocol-independent reason codes."""
    mappings: tuple[tuple[type[TwinkleServerError], str], ...] = (
        (TrainModeMismatchError, 'invalid_request'),
        (MissingGradientsError, 'missing_gradients'),
        (ResourceNotFoundError, 'resource_not_found'),
        (FullModeBusyError, 'full_mode_busy'),
        (InputTokensExceededError, 'input_tokens_exceeded'),
        (BatchSizeError, 'batch_size_invalid'),
        (RateLimitExceededError, 'rate_limit_exceeded'),
        (ResourceQuotaExceededError, 'resource_quota_exceeded'),
        (CheckpointScratchUnavailableError, 'checkpoint_scratch_unavailable'),
        (EndpointUnavailableError, 'endpoint_unavailable'),
        (ConcurrencyError, 'state_contention'),
        (StateBackendError, 'backend_gate_unavailable'),
        (RequestRejectedError, 'request_rejected'),
    )
    for error_type, reason_code in mappings:
        if isinstance(exc, error_type):
            return reason_code
    return 'internal_error'


class ComputeWorker:
    """Serial background worker that processes GPU compute tasks.

    Round-robins over per-adapter/per-token queues. A checkpoint keeps its
    replica's queue turn until the backend stops accessing the files.
    """

    def __init__(
            self,
            state: ServerState,
            config: TaskQueueConfig,
            task_metrics: MetricsRegistry | None,
            deployment_name: str,
            on_backend_timeout: Callable[[], Any] | None = None,
            *,
            compute_node: str | None = None,
            gpu_devices: Sequence[str] = (),
    ) -> None:
        self._state = state
        self._config = config
        self._task_metrics = task_metrics
        self._deployment_name = deployment_name
        self._compute_node = compute_node
        # Ray uses physical GPU indices or UUIDs in CUDA_VISIBLE_DEVICES.
        self._gpu_selector = '|'.join(gpu_devices)
        # Optional coroutine-returning callback fired on a backend timeout.
        self._on_backend_timeout = on_backend_timeout

        self.task_queues: OrderedDict[str, deque[QueuedTask]] = OrderedDict()
        self._queue_timers: dict[str, asyncio.TimerHandle] = {}
        self._queue_expirations: set[asyncio.Task] = set()
        self._request_ids: set[str] = set()
        self._task_outcomes: dict[str, dict[str, Any]] = {}
        self.new_task_event: asyncio.Event = asyncio.Event()

        self._worker_task: asyncio.Task | None = None
        self._started = False
        self._stopping = False
        self._start_lock = asyncio.Lock()
        # Strong references to tasks started by run_detached(); the event loop
        # only keeps weak ones.
        self._detached_tasks: dict[asyncio.Task, QueuedTask] = {}
        self._detached_reserved = 0
        self._checkpoints: dict[str, asyncio.Task] = {}

    def ensure_accepting(self) -> None:
        if self._stopping:
            raise ResourceExhaustedError('The replica is shutting down.')

    async def ensure_started(self) -> None:
        """Ensure the background worker coroutine is running; never reopen a stopped replica."""
        self.ensure_accepting()
        if self._started and self._worker_task is not None and not self._worker_task.done():
            return
        async with self._start_lock:
            self.ensure_accepting()
            if self._started and self._worker_task is not None and not self._worker_task.done():
                return
            self._worker_task = asyncio.create_task(self._worker_loop())
            self._started = True

    async def stop(self) -> None:
        """Cancel the worker and any detached tasks, and wait for them to exit."""
        self._stopping = True
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        detached = list(self._detached_tasks.items())
        for running, _ in detached:
            running.cancel()
        checkpoints = list(self._checkpoints.values())
        for running in checkpoints:
            running.cancel()
        await asyncio.gather(*checkpoints, *(running for running, _ in detached), return_exceptions=True)
        for running, task in detached:
            if (task.submission_fingerprint is None and running.cancelled()
                    and not await self._is_record_terminal(task.request_id)):
                logger.warning(
                    f'[ComputeWorker] Task {task.request_id} cancelled during replica shutdown',
                    extra=task.log_fields('cancelled'))
                await self._store_task_failed(
                    task,
                    'Sampler task stopped during replica shutdown.',
                    QueueState.ACTIVE.value,
                    reason_code='orphaned_replica')
        for queue_key in list(self.task_queues):
            await self.fail_queue_tasks(queue_key, 'Replica stopped before the task could execute.')
        await asyncio.gather(*self._queue_expirations, return_exceptions=True)
        self._worker_task = None
        self._started = False
        self._request_ids.clear()

    def enqueue(self, queue_key: str, task: QueuedTask) -> int:
        if queue_key not in self.task_queues:
            self.task_queues[queue_key] = deque()
        queue = self.task_queues[queue_key]
        queue.append(task)
        self._request_ids.add(task.request_id)
        remaining = self._config.queue_timeout - (time.monotonic() - task.created_at)
        self._queue_timers[task.request_id] = asyncio.get_running_loop().call_later(
            max(0, remaining), self._expire_queued, queue_key, task)
        return len(queue)

    def _cancel_queue_timer(self, task: QueuedTask) -> None:
        self._queue_timers.pop(task.request_id).cancel()

    def _expire_queued(self, queue_key: str, task: QueuedTask) -> None:
        self._queue_timers.pop(task.request_id)
        queue = self.task_queues[queue_key]
        queue.remove(task)
        if not queue:
            del self.task_queues[queue_key]
        waited = time.monotonic() - task.created_at
        self._record_queue_metrics(task, waited)
        self.notify_new_task()
        expiration = asyncio.create_task(self._fail_timed_out_task(task, waited))
        self._queue_expirations.add(expiration)

        def expired(done: asyncio.Task) -> None:
            self._queue_expirations.discard(done)
            if not done.cancelled() and (error := done.exception()) is not None:
                logger.error('Could not record queue timeout', exc_info=(type(error), error, error.__traceback__))

        expiration.add_done_callback(expired)

    def has_task(self, request_id: str) -> bool:
        """True while a task is queued or executing, including a terminal-future race."""
        return request_id in self._request_ids

    def get_task_outcome(self, request_id: str) -> dict[str, Any] | None:
        """Read bounded local execution facts, never infer them from a future status."""
        cutoff = time.time() - self._config.absolute_future_ttl(1)
        for identity, outcome in list(self._task_outcomes.items()):
            if outcome['finished_at'] <= cutoff:
                self._task_outcomes.pop(identity)
        outcome = self._task_outcomes.get(request_id)
        return dict(outcome) if outcome is not None else None

    async def finish_task(self,
                          task: QueuedTask,
                          executed: bool,
                          unsafe: bool = False,
                          finished_at: float | None = None) -> None:
        if task.on_finished is not None:
            self.get_task_outcome(task.request_id)
            self._task_outcomes[task.request_id] = {
                'state': 'unsafe' if unsafe else 'finished',
                'executed': executed,
                'finished_at': time.time() if finished_at is None else finished_at,
            }
        self._request_ids.discard(task.request_id)
        if task.on_finished is not None:
            acknowledged = await task.on_finished(executed, unsafe)
            if acknowledged is True:
                self._task_outcomes.pop(task.request_id, None)

    def total_queued(self) -> int:
        """Total number of pending tasks across all per-key queues."""
        return sum(map(len, self.task_queues.values()))

    def notify_new_task(self) -> None:
        """Wake the worker loop and refresh the queue-depth gauge (its single write point)."""
        self.new_task_event.set()
        self._record_queue_depth()

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def _task_tags(self, task: QueuedTask) -> dict[str, str]:
        tags = {'deployment': self._deployment_name, 'task_type': task.task_type or 'unknown'}
        if task.tenant_fingerprint:
            tags['tenant_fingerprint'] = task.tenant_fingerprint
        if task.base_model:
            tags['base_model'] = task.base_model
        return tags

    def record_admission(self, task: QueuedTask) -> None:
        if self._task_metrics and task.tenant_fingerprint and task.task_type in METERED_TASK_TYPES:
            tags = self._task_tags(task)
            self._task_metrics.usage_requests.add(1, attributes=tags)
            self._task_metrics.usage_input_tokens.add(task.input_tokens, attributes=tags)

    def _record_tasks_total(self, task: QueuedTask, status: str) -> None:
        if self._task_metrics:
            self._task_metrics.tasks_total.add(1, attributes={**self._task_tags(task), 'status': status})

    def _record_execution_time(self, task: QueuedTask, exec_time: float) -> None:
        if self._task_metrics:
            tags = self._task_tags(task)
            self._task_metrics.task_execution_seconds.record(exec_time, attributes=tags)

    def _record_queue_depth(self) -> None:
        """Single writer of the queue-depth gauge."""
        if self._task_metrics:
            total_depth = self.total_queued()
            self._task_metrics.queue_depth.set(total_depth, attributes={'deployment': self._deployment_name})

    def _record_queue_metrics(self, task: QueuedTask, queue_wait: float) -> None:
        if self._task_metrics:
            self._task_metrics.task_wait_seconds.record(queue_wait, attributes=self._task_tags(task))

    # ------------------------------------------------------------------

    async def _store_task_failed(
        self,
        task: QueuedTask,
        error: str,
        queue_state: str,
        queue_state_reason: str | None = None,
        *,
        reason_code: str = 'internal_error',
        attribution: str = 'server',
        traceback_text: str | None = None,
    ) -> None:
        """Store FAILED status with protocol-independent failure details."""
        failure = FutureFailureRecord(
            reason_code=reason_code,
            message=(error.splitlines() or [''])[0][:1024],
            attribution='user' if attribution == 'user' else 'server',
            diagnostic=traceback_text,
        )
        await self._state.store_future_status(
            task.request_id,
            TaskStatus.FAILED.value,
            task.model_id,
            failure=failure,
            queue_state=queue_state,
            queue_state_reason=queue_state_reason,
        )

    async def fail_queue_tasks(self, queue_key: str, reason: str) -> None:
        """Drain a queue and mark all pending tasks as FAILED."""
        q = self.task_queues.pop(queue_key, None)
        if q is None:
            return

        for task in q:
            self._cancel_queue_timer(task)
        self.notify_new_task()

        for task in q:
            logger.warning(
                f'[ComputeWorker] Task {task.request_id} failed before execution: {reason}',
                extra=task.log_fields('failed'))
            await self._store_task_failed(task, reason, QueueState.UNKNOWN.value, queue_state_reason=reason)
            await self.finish_task(task, False)

    # ------------------------------------------------------------------
    # Worker loop helpers
    # ------------------------------------------------------------------

    async def _fail_timed_out_task(self, task: QueuedTask, waited: float) -> None:
        """Mark a queue-timed-out task as FAILED and release it from the queue."""
        error = f'Queue timeout exceeded: waited {waited:.2f}s'
        logger.warning(f'[ComputeWorker] Task {task.request_id} {error}', extra=task.log_fields('timeout'))
        try:
            await self._store_task_failed(task, error, QueueState.PAUSED_CAPACITY.value, queue_state_reason=error)
            self._record_tasks_total(task, 'timeout')
        finally:
            await self.finish_task(task, False)

    async def submit_detached(self,
                              task: QueuedTask,
                              *,
                              replica_id: str | None,
                              absolute_deadline: float,
                              submission_fingerprint: str | None = None,
                              track_execution: bool = False) -> bool:
        """Own admission, future persistence and startup as one lifecycle."""
        self.reserve_detached()
        recoverable = task.task_type == 'sample' and submission_fingerprint is not None
        wrote_status = False
        try:
            fields = dict(
                model_id=task.model_id,
                queue_state=QueueState.ACTIVE.value,
                replica_id=None if recoverable else replica_id,
                absolute_deadline=absolute_deadline,
                owner_token=task.token)
            if track_execution:
                fields['execution_finished'] = False
            if submission_fingerprint is None:
                await self._state.store_future_status(task.request_id, TaskStatus.PENDING.value, **fields)
            elif not await self._state.create_pending_future(
                    task.request_id, submission_fingerprint=submission_fingerprint, awaiting_claim=recoverable, **
                    fields):
                self.release_detached()
                return False
            wrote_status = not recoverable
            self.run_detached(
                replace(task, submission_fingerprint=submission_fingerprint if recoverable else None),
                track_execution=track_execution,
                replica_id=replica_id)
        except BaseException:
            self.release_detached()
            if wrote_status:
                logger.warning(
                    f'[ComputeWorker] Task {task.request_id} could not start', extra=task.log_fields('failed'))
                await self._store_task_failed(
                    task,
                    'Replica stopped before the concurrent task could start.',
                    QueueState.ACTIVE.value,
                    reason_code='orphaned_replica')
            raise
        if not recoverable:
            self.record_admission(task)
        return True

    def reserve_detached(self) -> None:
        """Reserve before the future write, so capacity rejection leaves no record."""
        self.ensure_accepting()
        if self._detached_reserved >= self._config.concurrent_task_limit:
            raise ResourceExhaustedError('Concurrent compute capacity is unavailable on this replica.')
        self._detached_reserved += 1

    def release_detached(self) -> None:
        self._detached_reserved -= 1

    def run_detached(self, task: QueuedTask, *, track_execution: bool = False, replica_id: str | None = None) -> None:
        """Start ``task`` now, beside the serial loop instead of in its turn.

        For backends that batch concurrent requests themselves (vLLM); status records,
        execution timeout and failure mapping match a queued task.
        """
        if self._stopping:
            raise ResourceExhaustedError('The replica is shutting down.')
        execution = None
        fingerprint = task.submission_fingerprint

        def start():
            nonlocal execution
            execution = asyncio.create_task(task.coro_factory())
            return asyncio.shield(execution)

        async def run():
            claimed = False
            try:
                if fingerprint is not None:
                    # An unowned receipt may have multiple candidates. Only a worker
                    # that has taken the durable claim may enter or finish execution.
                    admission = asyncio.create_task(
                        self._state.try_start_submission_future(task.request_id, fingerprint, replica_id))
                    try:
                        claimed = await asyncio.shield(admission)
                    except asyncio.CancelledError:
                        while not admission.done():
                            try:
                                await asyncio.shield(admission)
                            except asyncio.CancelledError:
                                continue
                            except Exception:
                                break
                        if not admission.cancelled():
                            claimed = admission.result()
                        if claimed:
                            await self._store_task_failed(
                                task,
                                'Sampler task stopped after claiming execution.',
                                QueueState.ACTIVE.value,
                                reason_code='orphaned_replica')
                        raise
                    if not claimed:
                        return
                    self.record_admission(task)
                queue_wait = time.monotonic() - task.created_at
                self._record_queue_metrics(task, queue_wait)
                await self._process_task(replace(task, coro_factory=start), queue_wait, already_started=claimed)
            finally:
                # A timeout ends the client future, not the backend operation.
                # Retain this task's sole capacity reservation until it exits.
                if execution is not None:
                    await _cancel_and_drain(execution)
                if track_execution and (fingerprint is None or claimed):
                    await self._state.mark_future_execution_finished(task.request_id)

        running = asyncio.create_task(run())
        self._detached_tasks[running] = task
        scope = task.execution_scope
        if scope is not None:
            scope.track(running)

        def done(completed: asyncio.Task) -> None:
            self._detached_tasks.pop(completed, None)
            self.release_detached()
            if not completed.cancelled():
                error = completed.exception()
                if error is not None:
                    logger.error('Detached task failed', exc_info=(type(error), error, error.__traceback__))

        running.add_done_callback(done)

    async def _process_task(
        self,
        task: QueuedTask,
        queue_wait: float,
        checkpoint: CheckpointExecution | None = None,
        *,
        already_started: bool = False,
    ) -> None:
        """Run a single task: update status, run the coroutine, record metrics; handles
        execution timeout and general exceptions."""
        task_type = task.task_type or 'unknown'
        task_status = 'completed'
        exec_time = 0.0
        executed = False
        finished_at = None
        checkpoint_task: asyncio.Task | None = None
        queue_attrs = {
            **task.correlation_attrs(),
            'twinkle.deployment': self._deployment_name or 'unknown',
            'twinkle.wait_seconds': queue_wait,
        }
        with traced_operation('task_queue.execute', attrs=queue_attrs, parent_context=task.trace_context) as span:
            trace_id = get_trace_id()
            try:
                if not already_started and not await self._state.try_start_future(task.request_id):
                    task_status = 'cancelled'
                    logger.info(
                        f'[ComputeWorker] Task {task.request_id} was not acquired; skipping.',
                        extra=task.log_fields(task_status))
                    return
                binding = current_tenant_fingerprint.set(task.tenant_fingerprint)
                checkpoint_binding = checkpoint_execution.set(checkpoint)
                exec_start = time.monotonic()
                try:
                    if self._compute_node:
                        span.set_attribute('twinkle.compute_node', self._compute_node)
                        if self._gpu_selector:
                            span.set_attribute('twinkle.compute_gpus', self._gpu_selector)
                    executed = True
                    operation = task.coro_factory()
                    if checkpoint is not None:
                        # The future can time out while ranks or storage I/O still own the checkpoint.
                        checkpoint_task = asyncio.create_task(operation)
                        operation = asyncio.shield(checkpoint_task)
                    result = await asyncio.wait_for(operation, timeout=self._config.effective_execution_timeout)
                    finished_at = time.time()
                finally:
                    if checkpoint_task is not None and not checkpoint_task.done():
                        checkpoint_task.cancel()
                    exec_time = time.monotonic() - exec_start
                    checkpoint_execution.reset(checkpoint_binding)
                    current_tenant_fingerprint.reset(binding)
                    span.set_attribute('twinkle.execution_seconds', exec_time)
                output_tokens = None
                if isinstance(result, SamplingTaskResult):
                    result, output_tokens = result.response, result.output_tokens
                committed = await self._state.store_future_status(
                    task.request_id,
                    TaskStatus.COMPLETED.value,
                    task.model_id,
                    result=result,
                    queue_state=QueueState.ACTIVE.value,
                )
                if committed and output_tokens is not None and self._task_metrics and task.base_model:
                    self._task_metrics.usage_output_tokens.add(
                        output_tokens, attributes={'base_model': task.base_model})
                logger.info(
                    f'[ComputeWorker] Task {task.request_id} completed in {exec_time:.2f}s, type={task_type}',
                    extra=task.log_fields(task_status, trace_id))
            except asyncio.CancelledError:
                task_status = 'cancelled'
                logger.warning(
                    '[ComputeWorker] Task %s cancelled, type=%s',
                    task.request_id,
                    task_type,
                    extra=task.log_fields(task_status, trace_id))
                if not await self._is_record_terminal(task.request_id):
                    await self._store_task_failed(
                        task, ('Task stopped during replica shutdown.'
                               if self._stopping else 'Backend generation was cancelled.'),
                        QueueState.ACTIVE.value,
                        reason_code='orphaned_replica' if self._stopping else 'backend_cancelled')
                raise
            except BACKEND_TIMEOUT_EXCEPTIONS:
                task_status = 'timeout'
                set_span_error(span, 'execution_timeout')
                error = (f'Backend call timed out (bound {self._config.effective_execution_timeout}s), '
                         f'actual execution time: {exec_time:.2f}s')
                logger.error(
                    f'[ComputeWorker] Task {task.request_id} TIMEOUT after {exec_time:.2f}s, '
                    f'type={task_type}',
                    extra=task.log_fields(task_status, trace_id))
                # asyncio.TimeoutError and Ray_Get_Timeout are 504/Server.
                await self._store_task_failed(task, error, QueueState.ACTIVE.value, reason_code='execution_timeout')
            except BackendBusyError as exc:
                task_status = 'failed'
                set_span_error(span, 'backend_gate_unavailable')
                error = str(exc)
                logger.error(
                    '[ComputeWorker] Task %s refused after %.2fs, type=%s, reason=backend_gate_unavailable',
                    task.request_id,
                    exec_time,
                    task_type,
                    extra=task.log_fields('refused', trace_id))
                # Gate held by a leaked timed-out call -> 503/Server.
                await self._store_task_failed(
                    task, error, QueueState.ACTIVE.value, reason_code='backend_gate_unavailable')
            except TwinkleServerError as exc:
                # A missing gradient counts as a refusal even though the future still fails.
                # Only server errors keep a traceback.
                task_status = 'refused' if isinstance(exc, MissingGradientsError) else 'failed'
                is_server = exc.category is ErrorCategory.Server
                reason_code = _reason_code_for_server_error(exc)
                if is_server:
                    set_span_error(span, reason_code)
                    logger.error(
                        f'[ComputeWorker] Task {task.request_id} FAILED after {exec_time:.2f}s, '
                        f'type={task_type}, reason={reason_code}',
                        extra=task.log_fields(task_status, trace_id))
                else:
                    fields: dict[str, Any] = task.log_fields('refused', trace_id)
                    if isinstance(exc, MissingGradientsError):
                        fields.update(twinkle_reason_code=reason_code, twinkle_grad_ready=False)
                        if exc.seq_id is not None:
                            fields['twinkle_seq_id'] = exc.seq_id
                    logger.info(
                        f'[ComputeWorker] Task {task.request_id} rejected, type={task_type}, '
                        f'reason={reason_code}',
                        extra=fields)
                await self._store_task_failed(
                    task,
                    f'{type(exc).__name__}: {exc}',
                    QueueState.ACTIVE.value,
                    reason_code=reason_code,
                    attribution=exc.category.value,
                    traceback_text=traceback.format_exc() if is_server else None,
                )
            except RayActorError as exc:
                task_status = 'failed'
                set_span_error(span, 'backend_actor_died')
                error = _exception_summary(exc)
                logger.error(
                    f'[ComputeWorker] Task {task.request_id} FAILED after {exec_time:.2f}s, '
                    f'type={task_type}, error={type(exc).__name__}',
                    extra=task.log_fields(task_status, trace_id))
                await self._store_task_failed(
                    task,
                    error,
                    QueueState.ACTIVE.value,
                    reason_code='backend_actor_died',
                    traceback_text=traceback.format_exc(),
                )
                # The actor that would run the rest of this replica's queues is gone, so those
                # futures can never settle. Fail them now: a client waiting on one otherwise
                # blocks for its whole retrieve budget, and its executor thread is joined at exit.
                for queue_key in list(self.task_queues):
                    await self.fail_queue_tasks(queue_key, 'Backend actor died before the task could execute.')
            except Exception as exc:
                task_status = 'failed'
                set_span_error(span, type(exc).__name__)
                error = _exception_summary(exc)
                logger.error(
                    f'[ComputeWorker] Task {task.request_id} FAILED after {exec_time:.2f}s, '
                    f'type={task_type}, error={type(exc).__name__}',
                    extra=task.log_fields(task_status, trace_id))
                await self._store_task_failed(
                    task,
                    error,
                    QueueState.ACTIVE.value,
                    reason_code='internal_error',
                    traceback_text=traceback.format_exc(),
                )
            finally:
                if checkpoint_task is not None:
                    await _cancel_and_drain(checkpoint_task)
                if (task_status == 'timeout' and self._on_backend_timeout is not None
                        and (checkpoint is None or checkpoint.backend_unsafe)):
                    try:
                        await self._on_backend_timeout()
                    except Exception as exc:
                        logger.error('[ComputeWorker] Backend-timeout probe failed (%s)', type(exc).__name__)
                span.set_attribute('twinkle.task_outcome', task_status)
                if executed:
                    self._record_execution_time(task, exec_time)
                self._record_tasks_total(task, task_status)
                unsafe = executed and (checkpoint.backend_unsafe
                                       if checkpoint is not None else task_status in ('timeout', 'cancelled'))
                await self.finish_task(task, executed, unsafe, finished_at)

    async def _try_run_one(self) -> bool:
        """Take one task from the first nonempty queue and rotate any remaining work."""
        queue_key = next((key for key in self.task_queues if key not in self._checkpoints), None)
        if queue_key is None:
            return False

        queue = self.task_queues.pop(queue_key)
        task = queue.popleft()
        if queue:
            self.task_queues[queue_key] = queue
        self._cancel_queue_timer(task)
        queue_wait = time.monotonic() - task.created_at
        self._record_queue_metrics(task, queue_wait)
        self._record_queue_depth()

        if queue_wait > self._config.queue_timeout:
            await self._fail_timed_out_task(task, queue_wait)
            return True

        if task.checkpoint_kind is not None:
            await self._run_checkpoint(queue_key, task, queue_wait)
        else:
            await self._process_task(task, queue_wait)
        return True

    async def _run_checkpoint(self, queue_key: str, task: QueuedTask, queue_wait: float) -> None:
        checkpoint = CheckpointExecution()
        running = asyncio.create_task(self._process_task(task, queue_wait, checkpoint))
        self._checkpoints[queue_key] = running

        def finished(job: asyncio.Task) -> None:
            del self._checkpoints[queue_key]
            self.notify_new_task()
            if not job.cancelled() and (error := job.exception()) is not None:
                logger.error('Checkpoint task failed outside execution handling', exc_info=error)

        running.add_done_callback(finished)
        io_started = asyncio.create_task(checkpoint.io_started.wait())
        try:
            # The adapter keeps its place until completion. Other adapters can run
            # while the checkpoint uses shared storage, before or after GPU work.
            await asyncio.wait((running, io_started), return_when=asyncio.FIRST_COMPLETED)
        finally:
            io_started.cancel()

    async def _is_record_terminal(self, request_id: str) -> bool:
        """True if the future record already holds a Terminal_State."""
        record = await self._state.get_future(request_id)
        if record is None:
            return False
        return record.get('status') in (TaskStatus.COMPLETED.value, TaskStatus.FAILED.value, TaskStatus.CANCELLED.value)

    # ------------------------------------------------------------------
    # Main worker loop
    # ------------------------------------------------------------------

    async def _worker_loop(self) -> None:
        """Main worker loop: wait for work, run one task, repeat."""
        logger.info(f'[ComputeWorker] Started, queue_timeout={self._config.queue_timeout}, '
                    f'execution_timeout={self._config.execution_timeout}')
        # Python 3.10/3.11 wait_for can swallow cancellation when its child
        # completes simultaneously. Do not wait for more work after stop().
        while not self._stopping:
            try:
                self.new_task_event.clear()
                if not await self._try_run_one():
                    await self.new_task_event.wait()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.error('[ComputeWorker] Unexpected worker error', exc_info=True)
                continue
        logger.info('[ComputeWorker] Worker stopped')

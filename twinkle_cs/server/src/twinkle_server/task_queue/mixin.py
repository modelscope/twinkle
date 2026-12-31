# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Coroutine, Sequence
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.exceptions import BatchSizeError, ConfigError, InputTokensExceededError, RateLimitExceededError
from twinkle_server.identity import current_tenant_fingerprint
from twinkle_server.lifecycle.envelope import envelope_from_record
from twinkle_server.lifecycle.poll_config import long_poll_window
from twinkle_server.lifecycle.protocols import CheckpointKind
from twinkle_server.state.models import FutureFailureRecord
from twinkle_server.telemetry.metrics import MetricsRegistry
from twinkle_server.telemetry.tracing import get_trace_context
from typing import TYPE_CHECKING, Any

from twinkle.protocol.types.errors import QueueState
from twinkle.protocol.types.lifecycle import TERMINAL_STATUSES, TaskEnvelope, TaskStatus
from .backend_gate import BackendGate
from .rate_limiter import RateLimiter
from .types import ExecutionScope, QueuedTask
from .worker import ComputeWorker

if TYPE_CHECKING:
    from twinkle_server.state import ServerState

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


class TaskQueueMixin:
    """Mixin providing three task execution paths.

    - schedule_task / submit_and_peek: serial compute queue (single worker, round-robin
      across queues) for GPU operations (forward, backward, step, save, load, ...).
    - schedule_concurrent_task: same admission/status/failure handling but starts
      immediately; for backends that batch concurrent requests themselves (e.g. vLLM).
    - schedule_background_task: the supervised concurrent path for pure I/O.

    Inheriting classes must expose self.state: ServerState and call _init_task_queue()
    during __init__.
    """

    state: ServerState
    replica_id: str
    _telemetry_base_model: str | None = None

    def _init_task_queue(
            self,
            config: TaskQueueConfig | None = None,
            deployment_name: str = '',
            *,
            enable_admission_gate: bool = False,
            on_backend_timeout: Callable[[], Coroutine[Any, Any, None]] | None = None,
            on_distributed_failure: Callable[[], None] | None = None,
            collect_width: int = 1,
            telemetry_base_model: str | None = None,
            compute_node: str | None = None,
            gpu_devices: Sequence[str] = (),
    ) -> None:
        """Initialise the task queue, rate limiter, and compute worker.

        ``config`` must be a typed TaskQueueConfig (None builds a default).
        ``enable_admission_gate`` turns on the per-replica gate for call_backend
        (ModelManagement enables it; SamplerManagement does not). ``on_backend_timeout``
        runs after a backend timeout; ``collect_width`` is the number of actor results a
        backend call may collect and determines the persisted future deadline.
        """
        self._task_queue_config = config if config is not None else TaskQueueConfig()
        if self._task_queue_config.execution_timeout == 0:
            logger.warning(
                '[TaskQueue] execution_timeout=0: a finite %.0fs bound has replaced unbounded waiting '
                '(deployment=%s).', self._task_queue_config.effective_execution_timeout, deployment_name or 'unknown')
        # inline_fast_path_timeout must stay strictly under Long_Poll_Window; raised, not
        # asserted, because `python -O` strips asserts and would drop the invariant.
        _inline = self._task_queue_config.inline_fast_path_timeout
        _window = long_poll_window()
        if _inline >= _window:
            raise ConfigError(
                'inline_fast_path_timeout',
                _inline,
                message=(f'inline_fast_path_timeout ({_inline}s) must be < Long_Poll_Window '
                         f'({_window}s); lower it or raise TWINKLE_LONG_POLL_TIMEOUT.'))
        self._deployment_name = deployment_name
        self._telemetry_base_model = telemetry_base_model
        self._task_metrics = MetricsRegistry.get() if deployment_name else None
        self._future_absolute_ttl = self._task_queue_config.absolute_future_ttl(collect_width)

        self._rate_limiter = RateLimiter(
            rps_limit=self._task_queue_config.rps_limit,
            tps_limit=self._task_queue_config.tps_limit,
            window_seconds=self._task_queue_config.window_seconds,
            token_cleanup_multiplier=self._task_queue_config.token_cleanup_multiplier,
            token_cleanup_interval=self._task_queue_config.token_cleanup_interval,
            active_tokens_gauge=self._task_metrics.rate_limiter_active_tokens if self._task_metrics else None,
            deployment_name=deployment_name,
            replica_id=self.replica_id,
        )
        self._rate_limiter.start_cleanup_task()

        self._compute_worker = ComputeWorker(
            state=self.state,
            config=self._task_queue_config,
            task_metrics=self._task_metrics,
            deployment_name=deployment_name,
            on_backend_timeout=on_backend_timeout,
            compute_node=compute_node,
            gpu_devices=gpu_devices,
        )

        self._backend_gate = BackendGate(
            enable_admission_gate=enable_admission_gate, on_distributed_failure=on_distributed_failure)
        #: Strong references to in-flight fire-and-forget background tasks (see schedule_background_task).
        self._background_tasks: set = set()
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._submitting_request_ids: set[str] = set()
        self._queue_tasks: set[asyncio.Task] = set()

    @property
    def task_queue_config(self) -> TaskQueueConfig:
        """The deployment's validated queue config (public for cross-module readers)."""
        return self._task_queue_config

    @property
    def sequence_retention_s(self) -> float:
        return self.state.expiration_timeout + self._future_absolute_ttl

    async def call_backend(self,
                           fn: Callable[..., Any],
                           /,
                           *args: Any,
                           admit: bool = True,
                           wait_on_cancel: bool = False,
                           **kwargs: Any) -> Any:
        """Run one backend call outside the event loop (delegates to BackendGate).

        The ``self.call_backend`` name and call shape are load-bearing for the
        test_no_direct_backend_call static check.
        """
        return await self._backend_gate.call(fn, *args, admit=admit, wait_on_cancel=wait_on_cancel, **kwargs)

    def _future_deadline(self) -> float:
        ttl = getattr(self, '_future_absolute_ttl', self._task_queue_config.absolute_future_ttl(1))
        return time.time() + ttl

    @staticmethod
    def _queue_key(model_id: str | None, token: str | None) -> str:
        if model_id:
            return f'model:{model_id}'
        if token:
            return f'token:{token}'
        return 'default'

    async def _perform_preflight_checks(
        self,
        model_id: str | None,
        token: str | None,
        input_tokens: int,
        batch_size: int | None = None,
        data_world_size: int | None = None,
        batch_size_multiple: int | None = None,
        max_seq_tokens: int | None = None,
        apply_tps_limit: bool = True,
    ) -> None:
        """Run rate-limit and validation checks before queuing a task.

        On failure raises a RequestRejectedError subclass before any future write, so
        a rejected request leaves zero persisted state.
        """
        if not token or not self._task_queue_config.enabled:
            return

        # The context-window bound applies to a single sequence, not the batch total: a packed
        # training batch concatenates many sequences (each <= max_model_len) so its token sum
        # legitimately exceeds max_input_tokens. input_tokens stays the batch total for TPS
        # rate limiting; max_seq_tokens (longest single sequence) drives this admission check.
        seq_tokens = input_tokens if max_seq_tokens is None else max_seq_tokens
        if seq_tokens > self._task_queue_config.max_input_tokens:
            raise InputTokensExceededError(f'Input tokens ({seq_tokens}) exceed maximum allowed '
                                           f'({self._task_queue_config.max_input_tokens})')

        if batch_size is not None and data_world_size is not None:
            if batch_size < data_world_size:
                raise BatchSizeError(f'Batch size {batch_size} must be >= data world size {data_world_size}')
            if batch_size_multiple is not None:
                required_multiple = data_world_size * batch_size_multiple
                if batch_size % required_multiple != 0:
                    raise BatchSizeError(f'Batch size {batch_size} must be divisible by {required_multiple} '
                                         f'so each data-parallel shard gets a multiple of '
                                         f'{batch_size_multiple} examples')

        allowed, reason = await self._rate_limiter.check_and_record(token, input_tokens, apply_tps=apply_tps_limit)
        if not allowed:
            if self._task_metrics:
                self._task_metrics.rate_limit_rejections.add(1, attributes={'deployment': self._deployment_name})
            raise RateLimitExceededError(f'Rate limit exceeded: {reason}')

    async def _schedule_task(
        self,
        coro_factory: Callable[[], Coroutine],
        model_id: str | None = None,
        token: str | None = None,
        input_tokens: int = 0,
        batch_size: int | None = None,
        data_world_size: int | None = None,
        batch_size_multiple: int | None = None,
        task_type: str | None = None,
        request_id: str | None = None,
        checkpoint_kind: CheckpointKind | None = None,
        max_seq_tokens: int | None = None,
        apply_tps_limit: bool = True,
    ) -> dict[str, Any]:
        """Common enqueue path. Always persists status: the future record is the
        single delivery channel for both result and failure."""
        request_id = request_id or f'req_{uuid.uuid4().hex}'

        # Decision_Boundary: raises RequestRejectedError before any state write.
        await self._perform_preflight_checks(
            model_id=model_id,
            token=token,
            input_tokens=input_tokens,
            batch_size=batch_size,
            data_world_size=data_world_size,
            batch_size_multiple=batch_size_multiple,
            max_seq_tokens=max_seq_tokens,
            apply_tps_limit=apply_tps_limit,
        )

        task = QueuedTask(
            request_id=request_id,
            coro_factory=coro_factory,
            model_id=model_id,
            token=token,
            input_tokens=input_tokens,
            task_type=task_type,
            tenant_fingerprint=current_tenant_fingerprint.get(),
            base_model=self._telemetry_base_model,
            trace_context=get_trace_context(),
            created_at=time.monotonic(),
            training_id=model_id,
            checkpoint_kind=checkpoint_kind)
        # The training controller can reconcile its admission ticket before the
        # Redis future and local queue entry have been written.
        self._submitting_request_ids.add(request_id)
        try:
            await self._prepare_queued_task(task)
            if self._event_loop is None:
                self._event_loop = asyncio.get_running_loop()
            await self._enqueue_prepared_task(task)
        except BaseException:
            if task.on_finished is not None and await self.state.get_future(request_id) is None:
                await self._compute_worker.finish_task(task, False)
            raise
        finally:
            self._submitting_request_ids.discard(request_id)
        return {'request_id': request_id, 'model_id': model_id}

    async def _prepare_queued_task(self, task: QueuedTask) -> None:
        """Optional owner admission, after preflight and before any future write."""

    async def _enqueue_prepared_task(self, task: QueuedTask) -> None:
        request_id, model_id = task.request_id, task.model_id
        self._compute_worker.ensure_accepting()
        await self.state.store_future_status(
            request_id,
            TaskStatus.PENDING.value,
            model_id,
            queue_state=QueueState.ACTIVE.value,
            replica_id=getattr(self, 'replica_id', None),
            absolute_deadline=self._future_deadline(),
            owner_token=task.token,
        )

        try:
            await self._compute_worker.ensure_started()
        except BaseException:
            try:
                await self.state.store_future_status(
                    request_id,
                    TaskStatus.FAILED.value,
                    model_id,
                    failure=FutureFailureRecord(
                        reason_code='orphaned_replica',
                        attribution='server',
                        message='Replica stopped before the task could be enqueued.'))
            finally:
                logger.warning(f'[TaskQueue] Task {request_id} could not be enqueued', extra=task.log_fields('failed'))
                await self._compute_worker.finish_task(task, False)
            raise
        queue_key = self._queue_key(model_id=model_id, token=task.token)
        depth = self._compute_worker.enqueue(queue_key, task)
        try:
            self._compute_worker.record_admission(task)
            logger.info(
                f'[TaskQueue] Task {request_id} queued, type={task.task_type or "unknown"}, '
                f'model_id={model_id}, tenant_fingerprint={task.tenant_fingerprint}, '
                f'queue_depth={depth}, input_tokens={task.input_tokens}',
                extra=task.log_fields('queued'))
            await self.state.store_future_status(
                request_id,
                TaskStatus.QUEUED.value,
                model_id,
                queue_state=QueueState.ACTIVE.value,
            )
        finally:
            # Once enqueue succeeds the sleeping worker must always be woken, even
            # if an acknowledgement or status write fails afterwards.
            self._compute_worker.notify_new_task()

    async def schedule_task(
        self,
        coro_factory: Callable[[], Coroutine],
        model_id: str | None = None,
        token: str | None = None,
        input_tokens: int = 0,
        batch_size: int | None = None,
        data_world_size: int | None = None,
        batch_size_multiple: int | None = None,
        task_type: str | None = None,
        request_id: str | None = None,
        checkpoint_kind: CheckpointKind | None = None,
        max_seq_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Schedule a GPU compute task through the serial compute queue.

        Tasks run one at a time, round-robin across per-adapter/per-token queues; use
        for any operation that touches GPU state. Returns {'request_id', 'model_id'}.

        Args:
            coro_factory: Zero-argument callable that creates the coroutine.
            model_id: Adapter/model id for queue routing and result association.
            token: User token for rate limiting.
            input_tokens: Token count for TPS rate limiting.
            batch_size: Optional batch size, validated against data_world_size.
            data_world_size: Optional data world size for batch validation.
            task_type: Label for logging and metrics.
            max_seq_tokens: Longest single sequence in the batch; bounds the context-window
                admission check (defaults to input_tokens for single-sequence requests).
        """
        # The serial queue runs one compute task at a time, so serialization already bounds token
        # throughput; the per-second TPS budget (a concurrent-sampling guard) must not reject a
        # single packed training batch whose token total exceeds it. RPS admission still applies.
        return await self._schedule_task(
            coro_factory,
            model_id=model_id,
            token=token,
            input_tokens=input_tokens,
            batch_size=batch_size,
            data_world_size=data_world_size,
            batch_size_multiple=batch_size_multiple,
            task_type=task_type,
            request_id=request_id,
            checkpoint_kind=checkpoint_kind,
            max_seq_tokens=max_seq_tokens,
            apply_tps_limit=False,
        )

    async def schedule_concurrent_task(
        self,
        coro_factory: Callable[[], Coroutine],
        model_id: str | None = None,
        token: str | None = None,
        input_tokens: int = 0,
        task_type: str | None = None,
        request_id: str | None = None,
        execution_scope: ExecutionScope | None = None,
        submission_fingerprint: str | None = None,
        track_execution: bool = False,
        training_id: str | None = None,
        max_seq_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Schedule a compute task that runs now instead of in serial order.

        For backends that batch concurrent requests themselves (e.g. the vLLM sampler).
        Preflight, persisted future, execution timeout and failure mapping match
        schedule_task. Returns {'request_id', 'model_id'}.
        """
        request_id = request_id or f'req_{uuid.uuid4().hex}'

        # Decision_Boundary: raises RequestRejectedError before any state write.
        await self._perform_preflight_checks(
            model_id=model_id, token=token, input_tokens=input_tokens, max_seq_tokens=max_seq_tokens)

        task = QueuedTask(
            request_id=request_id,
            coro_factory=coro_factory,
            model_id=model_id,
            token=token,
            input_tokens=input_tokens,
            task_type=task_type,
            tenant_fingerprint=current_tenant_fingerprint.get(),
            base_model=self._telemetry_base_model,
            trace_context=get_trace_context(),
            created_at=time.monotonic(),
            execution_scope=execution_scope,
            training_id=training_id or model_id)
        started = await self._compute_worker.submit_detached(
            task,
            replica_id=getattr(self, 'replica_id', None),
            absolute_deadline=self._future_deadline(),
            submission_fingerprint=submission_fingerprint,
            track_execution=track_execution)
        if started:
            logger.info(
                f'[TaskQueue] Task {request_id} scheduled concurrently, type={task_type or "unknown"}, '
                f'model_id={model_id}, input_tokens={input_tokens}',
                extra=task.log_fields('started'))
        return {'request_id': request_id, 'model_id': model_id}

    # Poll cadence inside the Inline_Fast_Path window; the window bound
    # (config.inline_fast_path_timeout) is what actually caps submit latency.
    _INLINE_FAST_PATH_POLL = 0.005

    async def submit_concurrent_and_peek(self, coro_factory: Callable[[], Coroutine],
                                         **schedule_kwargs) -> TaskEnvelope:
        """Concurrent compute submission with the existing Twinkle future envelope."""
        admission = self.schedule_concurrent_task(coro_factory, **schedule_kwargs)
        if schedule_kwargs.get('track_execution'):
            # Once the tracked request is admitted it must be queryable even if the POST disconnects.
            submission = asyncio.create_task(admission)
            try:
                ref = await asyncio.shield(submission)
            except asyncio.CancelledError:
                self._queue_tasks.add(submission)
                submission.add_done_callback(self._queue_task_done)
                raise
        else:
            ref = await admission
        return await self._peek_terminal(ref['request_id'], fallback_status='pending')

    async def _peek_terminal(self, request_id: str, *, fallback_status: str) -> TaskEnvelope:
        """Poll a record up to the Inline_Fast_Path window; return a terminal envelope
        if it settled, else a non-terminal envelope with ``fallback_status``."""
        deadline = time.monotonic() + self._task_queue_config.inline_fast_path_timeout
        record = None
        while time.monotonic() < deadline:
            record = await self.state.get_future(request_id)
            if record is not None and record.get('status') in TERMINAL_STATUSES:
                return envelope_from_record(request_id, record)
            await asyncio.sleep(self._INLINE_FAST_PATH_POLL)
        return envelope_from_record(request_id, record, fallback_status=fallback_status)

    async def submit_and_peek(
        self,
        coro_factory: Callable[[], Coroutine],
        *,
        model_id: str | None = None,
        token: str | None = None,
        task_type: str | None = None,
        request_id: str | None = None,
        **schedule_kwargs: Any,
    ) -> TaskEnvelope:
        """Enqueue a task, then briefly wait so a fast op finishes in one round trip.

        Exceeding the window is not an error: the caller polls /twinkle/retrieve_future.
        A terminal record inside the window returns a terminal envelope; otherwise a
        non-terminal envelope carrying ``queue_state`` is returned.
        """
        ref = await self.schedule_task(
            coro_factory, model_id=model_id, token=token, task_type=task_type, request_id=request_id, **schedule_kwargs)
        return await self._peek_terminal(ref['request_id'], fallback_status='pending')

    async def schedule_background_task(
        self,
        coro_factory: Callable[[], Coroutine],
        model_id: str | None = None,
        task_type: str | None = None,
        token: str | None = None,
        *,
        request_id: str | None = None,
        submission_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Run pure I/O outside serial compute, with the same supervised lifecycle.

        Capacity, timeout, cancellation and shutdown are owned by ComputeWorker;
        background jobs must not create a second unsupervised execution path.
        """
        admission = self.schedule_concurrent_task(
            coro_factory,
            model_id=model_id,
            task_type=task_type,
            token=token,
            request_id=request_id,
            submission_fingerprint=submission_fingerprint)
        if submission_fingerprint is None:
            return await admission
        # A lost submit response must not interrupt registration and startup.
        submission = asyncio.create_task(admission)
        try:
            return await asyncio.shield(submission)
        except asyncio.CancelledError:
            self._queue_tasks.add(submission)
            submission.add_done_callback(self._queue_task_done)
            raise

    async def _fail_queue_tasks_async(self, queue_key: str, reason: str) -> None:
        await self._compute_worker.fail_queue_tasks(queue_key, reason)

    def fail_pending_tasks_for_model(self, model_id: str, reason: str) -> None:
        """Fail and drop all queued tasks for a model. Thread-safe."""
        queue_key = self._queue_key(model_id=model_id, token=None)
        if self._event_loop is None:
            logger.warning(f'[TaskQueue] fail_pending_tasks_for_model called without event loop: {queue_key}')
            return

        def _schedule() -> None:
            task = asyncio.create_task(self._fail_queue_tasks_async(queue_key, reason))
            self._queue_tasks.add(task)
            task.add_done_callback(self._queue_task_done)

        self._event_loop.call_soon_threadsafe(_schedule)

    def _queue_task_done(self, task: asyncio.Task) -> None:
        self._queue_tasks.discard(task)
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.error('Queue maintenance failed', exc_info=(type(error), error, error.__traceback__))

    async def shutdown_task_queue(self) -> None:
        """Gracefully shut down the compute queue and release resources."""
        await self._rate_limiter.stop_cleanup_task()
        await self._compute_worker.stop()
        await asyncio.gather(*self._queue_tasks, return_exceptions=True)
        self._backend_gate.shutdown()
        logger.debug('[TaskQueue] Task queue shutdown complete')

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import functools
import hmac
import time
from collections.abc import AsyncIterator
from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError
from typing import Any
from uuid import uuid4

from twinkle.protocol.types.lifecycle import TERMINAL_STATUSES
from twinkle.utils.logger import get_logger
from .backend.base import AtomicUpdateUnconfirmedError, StateBackend
from .base import BaseManager
from .models import FutureFailureRecord, FutureRecord, _now_iso

logger = get_logger()
_FUTURE_READ_BATCH = 128


def _deadline_failure() -> FutureFailureRecord:
    return FutureFailureRecord(
        reason_code='deadline_exceeded',
        message='Task exceeded the absolute survival bound without reaching a terminal state.',
        attribution='server',
    )


def _validate_submission(record: FutureRecord, fingerprint: str, token: str | None) -> None:
    if (record.owner_token or '') != (token or ''):
        raise ResourceNotFoundError('Unknown future')
    if not hmac.compare_digest(record.submission_fingerprint or '', fingerprint):
        raise RequestRejectedError('Idempotency key was already used for a different submission')


class FutureTransitions:
    """Pure, picklable atomic transitions; the manager owns I/O and retention."""

    terminal = TERMINAL_STATUSES
    cancellable = frozenset({'pending', 'queued'})
    order = {'pending': 0, 'queued': 1, 'running': 2}

    @staticmethod
    def awaits_execution_claim(existing: dict) -> bool:
        return existing.get('status') == 'pending' and bool(existing.get('awaiting_claim'))

    @staticmethod
    def update(
        existing: dict | None,
        *,
        request_id: str,
        new_status: str,
        model_id: str | None,
        reason: str | None,
        result: Any,
        failure: dict[str, Any] | None,
        queue_state: str | None,
        queue_state_reason: str | None,
        replica_id: str | None,
        absolute_deadline: float | None,
        now: str,
        owner_token: str | None = None,
    ) -> dict | None:
        """Atomic transform body for :meth:`FutureManager.store_status`.

        A static method remains picklable across the Ray actor boundary.

        A record already in a terminal state is never overwritten (returns ``None``,
        which ``update_atomic`` treats as "keep current value"). A write of a
        *different* terminal state is logged; a write of the *same* terminal state is
        dropped silently (State_Backend idempotent retries produce these and they
        indicate no defect).
        """
        existing_status = existing.get('status') if existing is not None else None
        if existing_status in FutureTransitions.terminal:
            if new_status != existing_status:
                logger.warning('future %s already terminal as %r; refusing %r', request_id, existing_status, new_status)
            return None
        if new_status in FutureTransitions.order and existing_status in FutureTransitions.order:
            if FutureTransitions.order[new_status] <= FutureTransitions.order[existing_status]:
                return None
        if new_status == 'cancelled' and existing_status == 'running':
            return None

        if existing is None:
            record = FutureRecord(
                owner_token=owner_token,
                status=new_status,
                model_id=model_id,
                reason=reason,
                result=result,
                failure=failure,
                queue_state=queue_state,
                queue_state_reason=queue_state_reason,
                replica_id=replica_id,
                absolute_deadline=absolute_deadline,
                created_at=now,
                updated_at=now,
            )
            return record.model_dump()

        updated = dict(existing)
        updated['status'] = new_status
        updated['model_id'] = model_id
        updated['updated_at'] = now
        # Ownership is assigned at admission or by start_submission, never here.
        if reason is not None:
            updated['reason'] = reason
        if new_status in FutureTransitions.terminal:
            if FutureTransitions.awaits_execution_claim(existing):
                updated['awaiting_claim'] = False
                if updated.get('execution_finished') is False:
                    updated['execution_finished'] = True
            if new_status in ('failed', 'cancelled'):
                updated['result'] = None
                updated['failure'] = failure
            else:
                updated['failure'] = None
                updated['result'] = result
        elif result is not None:
            updated['result'] = result
        if queue_state is not None:
            updated['queue_state'] = queue_state
        if queue_state_reason is not None:
            updated['queue_state_reason'] = queue_state_reason
        return updated

    @staticmethod
    def start(existing: dict | None, *, now: str) -> dict | None:
        """Acquire execution only from pending/queued, using the existing record."""
        if existing is None or existing.get('status') not in FutureTransitions.cancellable:
            return None
        return {**existing, 'status': 'running', 'queue_state': 'active', 'updated_at': now}

    @staticmethod
    def reject_submission(existing, *, record):
        if existing is None:
            return record
        _validate_submission(
            FutureRecord.model_validate(existing), record['submission_fingerprint'], record['owner_token'])
        if FutureTransitions.awaits_execution_claim(existing):
            return {
                **existing, 'status': 'failed',
                'failure': record['failure'],
                'awaiting_claim': False,
                'execution_finished': True,
                'updated_at': record['updated_at']
            }
        return None

    @staticmethod
    def start_submission(existing, *, fingerprint, replica_id, claim, now, claim_time):
        if existing is None or not FutureTransitions.awaits_execution_claim(existing):
            return None
        if not hmac.compare_digest(existing['submission_fingerprint'], fingerprint):
            return None
        deadline = existing.get('absolute_deadline')
        if deadline is not None and claim_time >= deadline:
            settled = FutureTransitions.finish_execution(existing, now=now) or existing
            return {
                **settled,
                'status': 'failed',
                'result': None,
                'updated_at': now,
                'awaiting_claim': False,
                'failure': _deadline_failure().model_dump(),
            }
        return {
            **existing,
            'status': 'running',
            'queue_state': 'active',
            'updated_at': now,
            'awaiting_claim': False,
            'replica_id': replica_id,
            'execution_claim': claim,
        }

    @staticmethod
    def fail_replica(existing: dict | None, *, replica_id: str, failure: dict, now: str) -> dict | None:
        if existing is None or existing.get('replica_id') != replica_id:
            return None
        settled = FutureTransitions.finish_execution(existing, now=now)
        if existing.get('status') in FutureTransitions.terminal:
            return settled
        return {**(settled or existing), 'status': 'failed', 'result': None, 'failure': failure, 'updated_at': now}

    @staticmethod
    def report_progress(existing: dict | None, *, progress: dict) -> dict | None:
        if existing is None or existing.get('status') != 'running':
            return None
        previous = existing.get('progress') or {}
        if all(previous.get(key) == value for key, value in progress.items()):
            return None
        snapshot = {**progress, 'sequence': previous.get('sequence', 0) + 1}
        return {**existing, 'progress': snapshot}

    @staticmethod
    def finish_execution(existing: dict | None, *, now: str) -> dict | None:
        if existing is None or existing.get('execution_finished') is not False:
            return None
        return {**existing, 'execution_finished': True, 'updated_at': now}

    @staticmethod
    def cancel(existing: dict | None, *, failure: dict, now: str) -> dict | None:
        """Atomic transform: cancel iff the task has not started (pending/queued).

        Returns ``None`` (no change) for running/terminal/missing records so a task
        already executing is never interrupted -- cancel is best-effort on the queue.
        """
        status = existing.get('status') if existing is not None else None
        if status not in FutureTransitions.cancellable:
            return None
        updated = dict(existing)
        updated['status'] = 'cancelled'
        updated['result'] = None
        updated['failure'] = failure
        updated['updated_at'] = now
        if FutureTransitions.awaits_execution_claim(existing):
            updated['awaiting_claim'] = False
            if updated.get('execution_finished') is False:
                updated['execution_finished'] = True
        return updated


class FutureManager(BaseManager[FutureRecord]):
    """Manage future state, terminal retention, and immutable task deadlines."""

    def __init__(self, backend: StateBackend, expiration_timeout: float) -> None:
        super().__init__(backend, 'future::', FutureRecord, expiration_timeout)

    # ----- Future-specific operations -----

    def watch_changes(self, request_id: str):
        return self._backend.watch_changes(self._make_key(request_id))

    async def create_pending(self, request_id: str, *, submission_fingerprint: str, **fields: Any) -> bool:
        """Register a deterministically named future without overwriting another submitter's record."""
        record = FutureRecord(status='pending', submission_fingerprint=submission_fingerprint, **fields)
        if await self._backend.set_nx(self._make_key(request_id), record.model_dump()):
            return True
        existing = await self.get_submission(request_id, submission_fingerprint, record.owner_token)
        if existing is None:
            raise ResourceNotFoundError('Submission receipt expired')
        return existing.awaits_execution_claim

    async def get_submission(self, request_id: str, fingerprint: str, token: str | None) -> FutureRecord | None:
        """A retained receipt can only replay the same payload for its owner."""
        record = await self.get(request_id)
        if record is None:
            return None
        _validate_submission(record, fingerprint, token)
        return record

    async def reject_submission(self, request_id: str, fingerprint: str, token: str | None,
                                failure: FutureFailureRecord) -> None:
        """Publish a pre-dispatch rejection unless another attempt already owns the receipt."""
        record = FutureRecord(
            status='failed',
            owner_token=token,
            submission_fingerprint=fingerprint,
            failure=failure,
            execution_finished=True)
        await self._backend.update_atomic(
            self._make_key(request_id),
            functools.partial(FutureTransitions.reject_submission, record=record.model_dump()),
        )

    async def store_status(
        self,
        request_id: str,
        status: str,
        model_id: str | None,
        reason: str | None = None,
        result: Any = None,
        failure: FutureFailureRecord | None = None,
        queue_state: str | None = None,
        queue_state_reason: str | None = None,
        replica_id: str | None = None,
        absolute_deadline: float | None = None,
        owner_token: str | None = None,
    ) -> bool:
        """Create or update a future record with the latest status.

        Uses :meth:`StateBackend.update_atomic` so that a slow retry writing
        ``pending`` cannot clobber a freshly committed terminal status — the
        backend serializes the read-transform-write triple for us.

        If the result object has a ``model_dump`` method (i.e. it is a Pydantic
        model) it is serialized to a plain dict before storage.
        """
        is_failure = status in ('failed', 'cancelled')
        if is_failure and failure is None:
            raise ValueError(f'{status} future requires a FutureFailureRecord')
        if is_failure and result is not None:
            raise ValueError(f'{status} future cannot carry result')
        if not is_failure and failure is not None:
            raise ValueError(f'{status} future cannot carry failure')
        if result is not None and hasattr(result, 'model_dump'):
            result = result.model_dump()
        failure_data = failure.model_dump() if failure is not None else None

        key = self._make_key(request_id)
        update = functools.partial(
            FutureTransitions.update,
            request_id=request_id,
            new_status=status,
            model_id=model_id,
            reason=reason,
            result=result,
            failure=failure_data,
            queue_state=queue_state,
            queue_state_reason=queue_state_reason,
            replica_id=replica_id,
            absolute_deadline=absolute_deadline,
            owner_token=owner_token,
            now=_now_iso(),
        )
        try:
            changed = await self._backend.update_atomic(key, update, return_changed=True)
        except AtomicUpdateUnconfirmedError:
            if status != 'pending':
                raise
            # Admission has not enqueued the operation. Reasserting the same
            # receipt is a no-op if EXEC committed; it cannot acquire execution.
            return await self._backend.update_atomic(key, update, return_changed=True)
        if changed and status in TERMINAL_STATUSES:
            await self._backend.notify_change(key)
        return changed

    async def try_start(self, request_id: str) -> bool:
        """True only when this attempt atomically acquired execution rights."""
        return await self._backend.update_atomic(
            self._make_key(request_id),
            functools.partial(FutureTransitions.start, now=_now_iso()),
            return_changed=True,
        )

    async def try_start_submission(self, request_id: str, fingerprint: str, replica_id: str | None) -> bool:
        """Only the claimant identified by this attempt may start the engine."""
        claim = uuid4().hex
        key = self._make_key(request_id)
        update = functools.partial(
            FutureTransitions.start_submission,
            fingerprint=fingerprint,
            replica_id=replica_id,
            claim=claim,
            now=_now_iso(),
            claim_time=time.time())
        try:
            record = await self._backend.update_atomic(key, update)
        except AtomicUpdateUnconfirmedError:
            # The same claim can be checked or retried without adopting another worker's result.
            record = await self._backend.update_atomic(key, update)
        return bool(record and record.get('status') == 'running' and record.get('execution_claim') == claim)

    async def fail_replica(self, replica_id: str, failure: FutureFailureRecord) -> None:
        """Settle work after its replica is confirmed stopped, without contacting it."""
        transform = functools.partial(
            FutureTransitions.fail_replica, replica_id=replica_id, failure=failure.model_dump(), now=_now_iso())
        async for request_id, record in self._iter_records():
            if record.replica_id == replica_id and (record.status not in TERMINAL_STATUSES
                                                    or record.execution_finished is False):
                await self._backend.update_atomic(self._make_key(request_id), transform)

    async def _iter_records(self) -> AsyncIterator[tuple[str, FutureRecord]]:
        # Bound each batch of potentially large Future results and model decoding work.
        ids = list(dict.fromkeys(await self.keys()))
        for start in range(0, len(ids), _FUTURE_READ_BATCH):
            records = await self.get_all(resource_ids=ids[start:start + _FUTURE_READ_BATCH])
            for entry in records.items():
                yield entry

    async def report_progress(self, request_id: str, progress: dict[str, Any]) -> None:
        await self._backend.update_atomic(
            self._make_key(request_id), functools.partial(FutureTransitions.report_progress, progress=progress))

    async def mark_execution_finished(self, request_id: str) -> None:
        await self._backend.update_atomic(
            self._make_key(request_id), functools.partial(FutureTransitions.finish_execution, now=_now_iso()))

    async def cancel_if_pending(self, request_id: str) -> str | None:
        """Cancel a task iff it has not started; return the resulting status.

        Writes a terminal ``cancelled`` record with a domain failure only when
        the current status is pending/queued -- a running task is left alone.
        Returns the record's status after the attempt, or ``None`` if there is no
        record for ``request_id``.
        """
        failure = FutureFailureRecord(
            reason_code='cancelled',
            message='Task cancelled by client',
            attribution='user',
        )
        result = await self._backend.update_atomic(
            self._make_key(request_id),
            functools.partial(FutureTransitions.cancel, failure=failure.model_dump(), now=_now_iso()),
        )
        return result.get('status') if result else None

    # ----- Cleanup -----

    async def cleanup_expired(
        self,
        cutoff_time: float,
        *,
        alive_replica_ids: set[str] | None = None,
    ) -> int:
        """Expire future records without ever deleting a non-terminal one.

        Processing matrix:

        | status       | replica alive | past deadline | action            |
        |--------------|---------------|---------------|-------------------|
        | Terminal and execution settled | — | ts < cutoff | delete            |
        | non-Terminal | yes           | no                | keep (untouched)  |
        | non-Terminal | yes           | yes               | write ``failed``  |
        | non-Terminal | no            | —                 | write ``failed``  |

        Args:
            cutoff_time: Unix timestamp; terminal records older than it are deleted.
            alive_replica_ids: replicas currently considered alive. ``None`` disables
                the orphan check (every non-terminal record is treated as owned).

        Returns:
            Number of terminal records removed (records written ``failed`` are not
            counted here; they are removed on a later pass once terminal).
        """
        now = time.time()
        expired_ids: list[str] = []
        async for request_id, record in self._iter_records():
            if record.status in FutureTransitions.terminal:
                timestamp = self._parse_timestamp(record.updated_at or record.created_at)
                # Keep the receipt while a tracked request may still be reading a snapshot.
                if timestamp < cutoff_time and record.execution_finished is not False:
                    expired_ids.append(request_id)
                continue

            # Non-terminal records are never deleted -- only ever written ``failed``.
            # Unowned background tasks have no replica; only explicit owners can be declared dead.
            replica_id = record.replica_id
            replica_alive = (replica_id is None or alive_replica_ids is None or replica_id in alive_replica_ids)
            if not replica_alive:
                await self.store_status(
                    request_id,
                    'failed',
                    record.model_id,
                    failure=FutureFailureRecord(
                        reason_code='orphaned_replica',
                        message='The replica that owned this task is no longer available.',
                        attribution='server',
                    ),
                    replica_id=replica_id,
                )
                continue
            deadline = record.absolute_deadline
            if deadline is None:
                deadline = self._parse_timestamp(record.created_at) + self.expiration_timeout
            if now > deadline:
                await self.store_status(
                    request_id,
                    'failed',
                    record.model_id,
                    failure=_deadline_failure(),
                    replica_id=replica_id,
                )

        for request_id in expired_ids:
            await self.remove(request_id)

        return len(expired_ids)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Cleanup orchestration and leader election; this module must not import telemetry --
resource-count publishing is driven via the on_become_leader/on_lose_leader callbacks."""
from __future__ import annotations

import asyncio
import functools
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextvars import Context
from typing import Any

from twinkle.utils.logger import get_logger
from .backend import StateBackend
from .base import BaseManager

logger = get_logger()

# ---------- Cleanup-leader election ------------------------------------------
# One leader per backend races for a TTL-scoped key: only the winner runs cleanup and
# publishes metrics, so multiple Serve workers do not multiply the work or the gauges.

LEADER_KEY = 'cleanup_leader'  # actual backend key: '<key_prefix>cleanup_leader'
LEASE_TTL = 30  # seconds — leader loses the lease after this without a renew
LEASE_RENEW = 10  # seconds — must be < LEASE_TTL/2 so two missed renews still beat the TTL


def _renew_if_owner(current: str | None, *, owner: str) -> str | None:
    """``update_atomic`` transform: only re-write the lease if it is still mine."""
    if current == owner:
        return owner
    return None


class ResourceCleanupCoordinator:
    """Owns the cleanup loop, the cascaded expiry across managers, and leader election."""

    def __init__(
        self,
        backend: StateBackend,
        managers: Mapping[str, BaseManager],
        *,
        cleanup_interval: float,
        expiration_timeout: float,
        sweep_processor_quotas: Callable[[], Awaitable[None]],
        on_become_leader: Callable[[], Awaitable[None]] | None = None,
        on_lose_leader: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._backend = backend
        self._managers = dict(managers)
        self._cleanup_interval = float(cleanup_interval)
        self._expiration_timeout = float(expiration_timeout)
        self._sweep_processor_quotas = sweep_processor_quotas
        self._on_become_leader = on_become_leader
        self._on_lose_leader = on_lose_leader

        self._lifecycle_lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task | None = None
        self._cleanup_running = False
        self._leader_id = uuid.uuid4().hex
        self._is_leader = False
        self._leader_task: asyncio.Task | None = None
        self._leader_running = False

    @property
    def is_leader(self) -> bool:
        return self._is_leader

    # ----- Resource cleanup -----

    async def cleanup_expired_resources(self) -> dict[str, int]:
        """Clean up expired sessions, models, sampling_sessions, and futures.

        Sessions expire based on last_heartbeat (or created_at). Models and sampling
        sessions are also cascade-expired when their owning session expires. Futures
        expire based on updated_at (or created_at).
        """
        current_time = time.time()
        cutoff_time = current_time - self._expiration_timeout

        session_mgr = self._managers['sessions']
        model_mgr = self._managers['models']
        sampling_mgr = self._managers['sampling_sessions']
        future_mgr = self._managers['futures']

        # Remove expired sessions in a single pass and cascade the SAME set to dependents,
        # closing the TOCTOU window of a session touched mid-cleanup.
        expired_session_ids, sessions_removed = await session_mgr.collect_and_remove_expired(cutoff_time)

        models_removed = await model_mgr.cleanup_expired(cutoff_time, expired_session_ids=expired_session_ids)
        samplings_removed = await sampling_mgr.cleanup_expired(cutoff_time, expired_session_ids=expired_session_ids)

        alive_replica_ids = await model_mgr.get_alive_replica_ids(self._expiration_timeout)
        futures_removed = await future_mgr.cleanup_expired(cutoff_time, alive_replica_ids=alive_replica_ids)
        await self._sweep_processor_quotas()

        return {
            'sessions': sessions_removed,
            'models': models_removed,
            'sampling_sessions': samplings_removed,
            'futures': futures_removed,
        }

    async def _cleanup_loop(self) -> None:
        """Periodic cleanup, gated by leader election so non-leader workers skip the sweep."""
        while self._cleanup_running:
            try:
                await asyncio.sleep(self._cleanup_interval)
                if not self._is_leader:
                    continue
                stats = await self.cleanup_expired_resources()
                if any(stats.values()):
                    logger.debug(f'[ServerState Cleanup] Removed expired resources: {stats}')
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning('[ServerState Cleanup] Error during cleanup (%s)', type(e).__name__)
                continue

    # ----- Leader election -----

    async def _leader_loop(self) -> None:
        """Acquire and renew the cleanup-leader lease every LEASE_RENEW seconds."""
        while self._leader_running:
            try:
                await self._try_acquire_or_renew()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning('[ServerState Leader] Renewal failed (%s)', type(e).__name__)
            await asyncio.sleep(LEASE_RENEW)

    async def _try_acquire_or_renew(self) -> None:
        was_leader = self._is_leader
        try:
            if self._is_leader:
                val = await self._backend.update_atomic(
                    LEADER_KEY,
                    functools.partial(_renew_if_owner, owner=self._leader_id),
                    ttl=LEASE_TTL,
                )
                self._is_leader = (val == self._leader_id)
            else:
                self._is_leader = await self._backend.set_nx(LEADER_KEY, self._leader_id, ttl=LEASE_TTL)
        except Exception as e:
            logger.warning('[ServerState Leader] Backend error during election (%s)', type(e).__name__)
            self._is_leader = False
            # A renewal failure does not prove current ownership. Leave the key
            # untouched: our lease expires naturally, or a successor owns it.

        if self._is_leader and not was_leader:
            logger.info(f'[ServerState] became cleanup leader (id={self._leader_id[:8]})')
            if self._on_become_leader is not None:
                await self._on_become_leader()
        elif not self._is_leader and was_leader:
            logger.warning(f'[ServerState] lost cleanup leadership (id={self._leader_id[:8]})')
            if self._on_lose_leader is not None:
                await self._on_lose_leader()

    # ----- Lifecycle -----

    async def start(self) -> bool:
        """Start the cleanup + leader-election tasks; idempotent, returns False if already running."""
        async with self._lifecycle_lock:
            if self._cleanup_running:
                return False
            self._cleanup_running = True
            self._leader_running = True
            self._cleanup_task = asyncio.create_task(self._cleanup_loop(), context=Context())
            self._leader_task = asyncio.create_task(self._leader_loop(), context=Context())
            return True

    async def stop(self) -> bool:
        """Stop the background cleanup + leader-election tasks. Returns ``False`` if not running."""
        async with self._lifecycle_lock:
            if not self._cleanup_running:
                return False
            self._cleanup_running = self._leader_running = False
            tasks = [task for task in (self._cleanup_task, self._leader_task) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._cleanup_task = self._leader_task = None
            was_leader, self._is_leader = self._is_leader, False
            # Do not delete an uncertain lease; its original TTL is the fence.
            if was_leader and self._on_lose_leader is not None:
                await self._on_lose_leader()
            return True

    async def get_cleanup_stats(self) -> dict[str, Any]:
        """Get current cleanup configuration and resource counts."""
        return {
            'expiration_timeout': self._expiration_timeout,
            'cleanup_interval': self._cleanup_interval,
            'cleanup_running': self._cleanup_running,
            'is_leader': self._is_leader,
            'leader_id': self._leader_id,
            'resource_counts': {
                'sessions': await self._managers['sessions'].count(),
                'models': await self._managers['models'].count(),
                'sampling_sessions': await self._managers['sampling_sessions'].count(),
                'futures': await self._managers['futures'].count(),
            },
        }

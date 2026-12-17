# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from twinkle_server.state import ServerState

from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError

from twinkle.utils.logger import get_logger

logger = get_logger()


class SessionResourceMixin(ABC):
    """Base mixin for session-bound resources with automatic expiration.

    Subclasses must call _init_resource_manager() in __init__ and override
    _on_resource_expired(); _validate_registration() may be overridden for
    custom validation.
    """

    # Type hint for state attribute that inheriting classes must provide
    state: ServerState

    # Resource type name for logging (override in subclass)
    _resource_type: str = 'resource'

    def _init_resource_manager(
        self,
        resource_timeout: float = 1800.0,
        resource_max_lifetime: float | None = None,
    ) -> None:
        """Initialize the resource manager; call from the subclass __init__.

        Args:
            resource_timeout: Session inactivity timeout in seconds.
            resource_max_lifetime: Maximum resource lifetime in seconds regardless
                of session liveness; None means no limit.
        """
        self._resource_timeout = resource_timeout
        self._resource_max_lifetime = resource_max_lifetime

        # resource_id -> lifecycle metadata, including the last time the shared state
        # backend confirmed that the owning session was alive.
        self._resource_records: dict[str, dict[str, Any]] = {}

        # Countdown task
        self._resource_countdown_running = False
        self._countdown_task: asyncio.Task | None = None

    async def _is_session_alive(self, session_id: str, resource_id: str, record: dict[str, Any]) -> bool:
        """Check session liveness with a bounded fail-open window.

        ``record`` is the caller-held lifecycle dict, passed in so a concurrent
        ``unregister_resource`` cannot turn a by-key lookup into a KeyError mid-sweep.
        """
        if not session_id:
            raise RuntimeError(f'registered {self._resource_type} {resource_id} has no session_id')

        try:
            last_heartbeat = await self.state.get_session_last_heartbeat(session_id)
        except Exception as exc:
            elapsed = time.time() - record['last_liveness_confirmed_at']
            logger.warning(
                '[%sManager] Session liveness probe failed for %s; bounded fail-open '
                'elapsed=%.3fs timeout=%.3fs error=%r',
                self._resource_type,
                resource_id,
                elapsed,
                self._resource_timeout,
                exc,
            )
            return elapsed < self._resource_timeout

        if last_heartbeat is None:
            return False

        now = time.time()
        alive = (now - last_heartbeat) < self._resource_timeout
        if alive:
            record['last_liveness_confirmed_at'] = now
        return alive

    def _validate_registration(self, resource_id: str, token: str, session_id: str) -> None:
        """Validate before registering a resource; override for custom validation.

        Raises RequestRejectedError if the required session ID is absent.
        """
        if not session_id:
            raise RequestRejectedError(
                f'session_id must be provided when registering {self._resource_type} {resource_id}')

    def _create_resource_record(self, token: str, session_id: str) -> dict[str, Any]:
        """Create a new resource record dict. Override to add custom fields."""
        now = time.time()
        return {
            'token': token,
            'session_id': session_id,
            'created_at': now,
            'state': {},
            'expiring': False,
            'last_liveness_confirmed_at': now,
        }

    def register_resource(self, resource_id: str, token: str, session_id: str) -> None:
        """Register a new resource for lifecycle tracking.

        Raises RequestRejectedError if session_id is None or empty.
        """
        self._validate_registration(resource_id, token, session_id)

        self._resource_records[resource_id] = self._create_resource_record(token, session_id)
        logger.debug(f'[{self._resource_type}Manager] Registered {self._resource_type} {resource_id} '
                     f'(session: {session_id})')

    def unregister_resource(self, resource_id: str) -> bool:
        """Unregister a resource; returns True if it was found and removed."""
        if resource_id in self._resource_records:
            del self._resource_records[resource_id]
            logger.debug(f'[{self._resource_type}Manager] Unregistered {self._resource_type} {resource_id}')
            return True
        return False

    def get_resource_info(self, resource_id: str) -> dict[str, Any] | None:
        """Return the resource information dict, or None if not found."""
        return self._resource_records.get(resource_id)

    def set_resource_state(self, resource_id: str, key: str, value: Any) -> None:
        """Set a per-resource state value."""
        info = self._resource_records.get(resource_id)
        if info is None:
            return
        state = info.setdefault('state', {})
        state[key] = value

    def get_resource_state(self, resource_id: str, key: str, default: Any = None) -> Any:
        """Get a per-resource state value."""
        info = self._resource_records.get(resource_id)
        if info is None:
            return default
        state = info.get('state') or {}
        return state.get(key, default)

    def clear_resource_state(self, resource_id: str) -> None:
        """Clear all per-resource state values."""
        info = self._resource_records.get(resource_id)
        if info is None:
            return
        info['state'] = {}

    def find_active_resource(self, exclude: str | None = None) -> str | None:
        """Return the id of an active (registered, not ``expiring``) resource, or None.

        ``exclude`` (a resource id) is skipped so a caller can ask whether any *other*
        resource is active without counting itself.
        """
        for rid, info in self._resource_records.items():
            if rid != exclude and not info.get('expiring'):
                return rid
        return None

    def assert_resource_exists(self, resource_id: str) -> None:
        """Validate that a resource exists and is not expiring.

        Raises ResourceNotFoundError (user-facing 404); raised rather than asserted so
        it survives ``python -O`` and is not classified as a 500.
        """
        info = self._resource_records.get(resource_id)
        if not (resource_id and info is not None and not info.get('expiring')):
            raise ResourceNotFoundError(f'{self._resource_type} {resource_id} not found')

    async def _on_resource_liveness_confirmed(self, resource_id: str) -> bool:
        """Refresh any resource-specific lease after a successful session probe.

        Return False when the lease has been lost and the local resource must be
        expired to avoid running outside its quota.
        """
        return True

    @abstractmethod
    async def _on_resource_expired(self, resource_id: str) -> None:
        """Hook called when a resource expires; must be implemented by subclasses."""
        raise NotImplementedError(f'_on_resource_expired must be implemented by {self.__class__.__name__}')

    async def _resource_countdown_loop(self) -> None:
        """Background loop: expire resources past max lifetime or with dead sessions,
        call _on_resource_expired(), then remove them from tracking."""
        logger.debug(f'[{self._resource_type}Manager] Countdown task started '
                     f'(session_timeout={self._resource_timeout}s)')
        while self._resource_countdown_running:
            try:
                await asyncio.sleep(10)

                expired_resources: list[tuple[str, str | None, str | None]] = []
                # Create snapshot to avoid modification during iteration
                resource_snapshot = list(self._resource_records.items())
                for resource_id, info in resource_snapshot:
                    if info.get('expiring'):
                        continue

                    session_id = info.get('session_id')
                    created_at = info.get('created_at', 0.0)
                    now = time.time()

                    # Check max lifetime first (no async call needed)
                    if self._resource_max_lifetime and now - created_at >= self._resource_max_lifetime:
                        logger.debug(f'[{self._resource_type}Manager] {self._resource_type} {resource_id} '
                                     f'exceeded max lifetime ({self._resource_max_lifetime}s), marking as expired')
                        info['expiring'] = True
                        info['state'] = {}
                        token = info.get('token')
                        expired_resources.append((resource_id, token, session_id))
                        continue

                    session_alive = await self._is_session_alive(session_id, resource_id, info)
                    if session_alive:
                        session_alive = await self._on_resource_liveness_confirmed(resource_id)
                    session_expired = not session_alive
                    logger.debug(f'[{self._resource_type}Manager] {self._resource_type} {resource_id} session check '
                                 f'(session_id={session_id}, session_alive={not session_expired})')

                    if session_expired:
                        info['expiring'] = True
                        info['state'] = {}  # best-effort clear
                        token = info.get('token')
                        expired_resources.append((resource_id, token, session_id))

                for resource_id, _token, session_id in expired_resources:
                    success = False
                    try:
                        await self._on_resource_expired(resource_id)
                        logger.info(f'[{self._resource_type}Manager] {self._resource_type} {resource_id} expired '
                                    f'(reason=session_expired, session={session_id})')
                        success = True
                    except Exception as e:
                        logger.warning(f'[{self._resource_type}Manager] Error while expiring {self._resource_type} '
                                       f'{resource_id}: {e}')
                    finally:
                        if success:
                            self._resource_records.pop(resource_id, None)
                        else:
                            info = self._resource_records.get(resource_id)
                            if info is not None:
                                info['expiring'] = False

            except Exception as e:
                logger.warning('[%sManager] Error in countdown loop (%s)', self._resource_type, type(e).__name__)
                continue

        logger.debug(f'[{self._resource_type}Manager] Countdown task stopped')

    def _ensure_countdown_started(self) -> None:
        """Ensure the countdown task is started. Call from async context."""
        if not self._resource_countdown_running:
            self._resource_countdown_running = True
            self._countdown_task = asyncio.create_task(self._resource_countdown_loop())
            logger.debug(f'[{self._resource_type}Manager] Countdown task started')

    def stop_resource_countdown(self) -> None:
        """Stop the background countdown task."""
        if self._resource_countdown_running:
            self._resource_countdown_running = False
            if self._countdown_task:
                self._countdown_task.cancel()
            logger.debug(f'[{self._resource_type}Manager] Countdown task stopped')

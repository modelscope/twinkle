# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import asyncio
import contextvars
import json
import random
from collections.abc import Callable
from contextlib import contextmanager
from time import monotonic
from twinkle_server.telemetry.metrics import MetricsRegistry
from typing import Any

from twinkle.utils.logger import get_logger
from .base import AtomicUpdateUnconfirmedError, ConcurrencyError, StateBackend

logger = get_logger()

try:
    import redis.asyncio as aioredis
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError
    from redis.exceptions import WatchError

    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False

# Bound on WATCH+MULTI+EXEC retries for worst-case single-key contention; each retry
# adds a round-trip, so going higher only delays the error without preventing it.
_UPDATE_ATOMIC_MAX_RETRIES = 16
# Jittered exponential backoff cap; first retry sleeps ~5 ms, last around 80 ms.
_UPDATE_ATOMIC_BASE_BACKOFF_SECONDS = 0.005
_UPDATE_ATOMIC_MAX_BACKOFF_SECONDS = 0.080
_SUBSCRIBE_RETRY_SECONDS = 5.0


class RedisBackend(StateBackend):
    """Redis state backend: JSON-serialized string values via ``redis.asyncio``,
    TTL managed by Redis native EXPIRE."""

    def __init__(self, redis_url: str, key_prefix: str = '') -> None:
        if not _REDIS_AVAILABLE:
            raise ImportError('redis package required. Install with: pip install redis')
        self._redis_url = redis_url
        self._client = aioredis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix
        self._metrics = MetricsRegistry.get()
        self._channel = self._make_key('future_updates')
        self._listener: asyncio.Task | None = None
        self._subscribe_retry_at = 0.0
        self._waiters: dict[str, set[asyncio.Event]] = {}

    async def notify_change(self, key: str) -> None:
        # Never include PUBLISH in MULTI: a Pub/Sub ACL error must not reject or
        # obscure a successful state transition. Only the logical key is sent.
        try:
            async with asyncio.timeout(0.05):
                await self._client.publish(self._channel, key)
        except Exception as exc:
            logger.warning_once('Redis PUBLISH failed (%s). Readers will poll for results.', type(exc).__name__)

    async def _listen(self) -> None:
        """Share one subscription across all in-flight retrieves on this backend."""
        try:
            # A permanent subscription must not exhaust a bounded pool used for state reads.
            async with aioredis.from_url(self._redis_url, decode_responses=True) as client, client.pubsub() as pubsub:
                await pubsub.subscribe(self._channel)
                async for message in pubsub.listen():
                    if message['type'] == 'subscribe':
                        # Re-read to cover writes before the initial subscription or a reconnect.
                        for group in self._waiters.values():
                            for event in group:
                                event.set()
                    elif message['type'] == 'message':
                        for event in self._waiters.get(message['data'], ()):
                            event.set()
        except Exception as exc:
            # A persistent ACL denial must not open a new connection on every retrieve.
            self._subscribe_retry_at = monotonic() + _SUBSCRIBE_RETRY_SECONDS
            logger.warning_once('Redis subscription failed (%s). Falling back to polling.', type(exc).__name__)

    @contextmanager
    def watch_changes(self, key: str):
        if self._listener is None or self._listener.done():
            if monotonic() < self._subscribe_retry_at:
                yield None
                return
            self._listener = asyncio.create_task(self._listen(), context=contextvars.Context())
        event = asyncio.Event()
        group = self._waiters.setdefault(key, set())
        group.add(event)
        try:
            yield event
        finally:
            group.remove(event)
            if not group:
                del self._waiters[key]

    def _make_key(self, key: str) -> str:
        """Add namespace prefix to key."""
        return f'{self._prefix}{key}' if self._prefix else key

    def _strip_prefix(self, key: str) -> str:
        """Remove namespace prefix from full key."""
        return key[len(self._prefix):] if self._prefix else key

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store key-value pair with optional TTL in seconds."""
        real_key = self._make_key(key)
        data = json.dumps(value)
        if ttl is not None:
            await self._client.set(real_key, data, ex=ttl)
        else:
            await self._client.set(real_key, data)

    async def _retry_read(self, operation, *args):
        """Retry only read commands after a stale pooled connection is discarded.

        Writes/EXEC are excluded: a lost acknowledgement does not prove the mutation
        failed, so replay could apply it twice.
        """
        for attempt in range(3):
            try:
                result = await operation(*args)
                self._metrics.redis_health.set(1)
                return result
            except (RedisConnectionError, RedisTimeoutError):
                self._metrics.redis_health.set(0)
                if attempt == 2:
                    raise
                await asyncio.sleep(0.05 * (attempt + 1))

    async def get(self, key: str) -> Any | None:
        """Retrieve value, return None if not found or expired."""
        real_key = self._make_key(key)
        raw = await self._retry_read(self._client.get, real_key)
        if raw is None:
            return None
        return json.loads(raw)

    async def delete(self, key: str) -> None:
        """Delete key, silently ignore if not found."""
        real_key = self._make_key(key)
        await self._client.delete(real_key)

    async def exists(self, key: str) -> bool:
        """Check if key exists and is not expired."""
        real_key = self._make_key(key)
        return bool(await self._retry_read(self._client.exists, real_key))

    async def keys(self, pattern: str) -> list[str]:
        """Return key names matching the pattern via non-blocking SCAN; KEYS can stall
        the server on large keyspaces."""
        real_pattern = self._make_key(pattern)
        out: list[str] = []
        async for key in self._client.scan_iter(match=real_pattern, count=500):
            out.append(self._strip_prefix(key))
        return out

    async def count(self, pattern: str) -> int:
        """Count keys matching the pattern."""
        return len(await self.keys(pattern))

    async def set_nx(self, key: str, value: Any, ttl: int | None = None) -> bool:
        """Set if not exists. Return True if successfully set, False if key already exists."""
        real_key = self._make_key(key)
        data = json.dumps(value)
        if ttl is not None:
            result = await self._client.set(real_key, data, nx=True, ex=ttl)
        else:
            result = await self._client.set(real_key, data, nx=True)
        return result is not None

    async def update_atomic(
        self,
        key: str,
        transform: Callable[[Any | None], Any | None],
        ttl: int | None = None,
        *,
        return_changed: bool = False,
    ) -> Any | None:
        """WATCH/GET/MULTI/SET/EXEC with bounded retries and jittered backoff on WatchError.

        Raises ConcurrencyError when the retry budget is spent; callers decide whether
        to skip (touch/heartbeat) or reraise (lease renewal).
        """
        real_key = self._make_key(key)
        connection_failures = 0
        for attempt in range(_UPDATE_ATOMIC_MAX_RETRIES):
            async with self._client.pipeline() as pipe:
                executing = False
                try:
                    await pipe.watch(real_key)
                    raw = await pipe.get(real_key)
                    current = json.loads(raw) if raw is not None else None
                    new_value = transform(current)
                    if new_value is None:
                        await pipe.unwatch()
                        self._metrics.redis_update_atomic_retries.record(attempt)
                        return False if return_changed else current
                    pipe.multi()
                    if ttl is not None:
                        pipe.set(real_key, json.dumps(new_value), ex=ttl)
                    else:
                        pipe.set(real_key, json.dumps(new_value))
                    executing = True
                    await pipe.execute()
                    self._metrics.redis_update_atomic_retries.record(attempt)
                    return True if return_changed else new_value
                except (WatchError, RedisConnectionError, RedisTimeoutError) as exc:
                    # redis-py can wrap a lost watched connection as WatchError.
                    conflict = (
                        isinstance(exc, WatchError) and not isinstance(exc.__context__,
                                                                       (RedisConnectionError, RedisTimeoutError))
                        and not str(exc).startswith(('A ConnectionError occurred', 'A TimeoutError occurred')))
                    if conflict:
                        self._metrics.redis_update_atomic_conflicts.add(1)
                        delay = random.random() * min(
                            _UPDATE_ATOMIC_BASE_BACKOFF_SECONDS * (2**attempt),
                            _UPDATE_ATOMIC_MAX_BACKOFF_SECONDS,
                        )
                    else:
                        self._metrics.redis_health.set(0)
                        if executing:
                            raise AtomicUpdateUnconfirmedError('Atomic update outcome could not be confirmed') from exc
                        connection_failures += 1
                        if connection_failures >= 3:
                            if isinstance(exc, WatchError):
                                raise RedisConnectionError('Redis connection unavailable before atomic update') from exc
                            raise
                        # Before EXEC there was no mutation, so reconnecting is safe.
                        delay = 0.05 * connection_failures
            await asyncio.sleep(delay)
        self._metrics.redis_update_atomic_retries.record(_UPDATE_ATOMIC_MAX_RETRIES)
        raise ConcurrencyError(f'update_atomic exhausted {_UPDATE_ATOMIC_MAX_RETRIES} retries on key {key!r}')

    async def mget(self, keys: list[str]) -> list[Any | None]:
        """Batch-read via native Redis MGET — single round-trip."""
        if not keys:
            return []
        real_keys = [self._make_key(k) for k in keys]
        raw_values = await self._retry_read(self._client.mget, real_keys)
        return [json.loads(v) if v is not None else None for v in raw_values]

    async def close(self) -> None:
        """Close Redis connection."""
        if self._listener is not None:
            self._listener.cancel()
            await asyncio.gather(self._listener, return_exceptions=True)
            self._listener = None
        await self._client.aclose()

    async def health_check(self) -> bool:
        """Check if Redis is healthy and available."""
        try:
            healthy = bool(await self._retry_read(self._client.ping))
        except Exception:
            healthy = False
        self._metrics.redis_health.set(1 if healthy else 0)
        return healthy

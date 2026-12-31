# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import logging
import time

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


class RateLimiter:
    """Sliding-window rate limiter enforcing per-token rps and tps limits.

    Inactive tokens are removed after token_cleanup_multiplier * window_seconds
    of inactivity to bound memory growth.
    """

    def __init__(
        self,
        rps_limit: float,
        tps_limit: float,
        window_seconds: float = 1.0,
        token_cleanup_multiplier: float = 10.0,
        token_cleanup_interval: float = 60.0,
        active_tokens_gauge=None,
        deployment_name: str = '',
        replica_id: str = '',
    ):
        """Initialize the rate limiter.

        Args:
            rps_limit: Max requests/s per user token per replica; 0 disables the limit.
            tps_limit: Max input tokens/s per user token per replica; 0 disables the limit.
            window_seconds: Time window for rate limiting.
            token_cleanup_multiplier: Inactive tokens are removed after this many windows.
            token_cleanup_interval: Cleanup task period in seconds.
            active_tokens_gauge: Optional gauge adapter for the active token count.
            deployment_name: Metrics label.
            replica_id: Metrics label.
        """
        self.rps_limit = rps_limit
        self.tps_limit = tps_limit
        self.window_seconds = window_seconds
        self.token_cleanup_multiplier = token_cleanup_multiplier
        self.token_cleanup_interval = token_cleanup_interval

        # Dict mapping user token -> list of (timestamp, token_count) tuples
        self._token_requests: dict[str, list[tuple[float, int]]] = {}
        # Track last activity time for each token
        self._last_activity: dict[str, float] = {}

        # Async lock for rate limiting operations
        self._lock = asyncio.Lock()

        # Cleanup tasks
        self._cleanup_task: asyncio.Task | None = None
        self._cleanup_started = False

        # Metrics gauge for active token count
        self._active_tokens_gauge = active_tokens_gauge
        self._metric_tags = {}
        if deployment_name:
            self._metric_tags['deployment'] = deployment_name
        if replica_id:
            self._metric_tags['replica'] = replica_id

    def _cleanup_old_requests(self, token: str, current_time: float) -> None:
        """Remove requests outside the sliding window."""
        if token not in self._token_requests:
            return
        cutoff_time = current_time - self.window_seconds
        self._token_requests[token] = [(ts, count) for ts, count in self._token_requests[token] if ts > cutoff_time]

        # Remove token completely if it has no requests in the current window
        if not self._token_requests[token]:
            del self._token_requests[token]
            if token in self._last_activity:
                del self._last_activity[token]

    async def _cleanup_inactive_tokens(self) -> None:
        """Background task that periodically removes inactive tokens."""
        logger.debug(f'[RateLimiter] Cleanup task started (interval={self.token_cleanup_interval}s)')
        while True:
            try:
                await asyncio.sleep(self.token_cleanup_interval)

                async with self._lock:
                    current_time = time.time()
                    inactive_threshold = current_time - (self.window_seconds * self.token_cleanup_multiplier)

                    tokens_to_remove = [
                        token for token, last_time in self._last_activity.items() if last_time < inactive_threshold
                    ]

                    for token in tokens_to_remove:
                        if token in self._token_requests:
                            del self._token_requests[token]
                        if token in self._last_activity:
                            del self._last_activity[token]

                    if tokens_to_remove:
                        logger.debug(f'[RateLimiter] Cleaned up {len(tokens_to_remove)} inactive tokens. '
                                     f'Active tokens remaining: {len(self._token_requests)}')

                    if self._active_tokens_gauge is not None:
                        self._active_tokens_gauge.set(len(self._token_requests), attributes=self._metric_tags)

            except asyncio.CancelledError:
                logger.debug('[RateLimiter] Cleanup task cancelled')
                break
            except Exception as e:
                logger.warning('[RateLimiter] Error in cleanup task (%s)', type(e).__name__)
                continue

    def start_cleanup_task(self) -> None:
        """Start the background cleanup task. Safe to call multiple times."""
        if not self._cleanup_started:
            self._cleanup_task = asyncio.create_task(self._cleanup_inactive_tokens())
            self._cleanup_started = True
            logger.debug('[RateLimiter] Background cleanup task started')

    async def stop_cleanup_task(self) -> None:
        """Stop the background cleanup task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.debug('[RateLimiter] Background cleanup task stopped')

    async def check_and_record(self,
                               token: str,
                               input_tokens: int,
                               *,
                               apply_tps: bool = True) -> tuple[bool, str | None]:
        """Check if the request is allowed and record it if so; returns (allowed, reason).

        ``apply_tps=False`` skips the token-rate check for serial compute tasks: the serial queue
        already bounds throughput by running one task at a time, and a single packed training batch
        legitimately carries more tokens than the per-second sampling budget (it is processed over
        several seconds, not one). RPS admission still applies.
        """
        async with self._lock:
            current_time = time.time()
            self._cleanup_old_requests(token, current_time)

            if token not in self._token_requests:
                self._token_requests[token] = []
            self._last_activity[token] = current_time

            requests = self._token_requests[token]
            request_count = len(requests)
            token_count = sum(count for _, count in requests)

            if self.rps_limit > 0 and request_count >= self.rps_limit:
                return False, f'RPS limit exceeded: {request_count}/{self.rps_limit} requests/s'

            if apply_tps and self.tps_limit > 0 and token_count + input_tokens > self.tps_limit:
                return False, f'TPS limit exceeded: {token_count + input_tokens}/{self.tps_limit} tokens/s'

            self._token_requests[token].append((current_time, input_tokens))
            if self._active_tokens_gauge is not None:
                self._active_tokens_gauge.set(len(self._token_requests), attributes=self._metric_tags)
            return True, None

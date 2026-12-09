# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Finite bounds used when configuration omits a limit and by long-running methods.
_ZERO_EXECUTION_TIMEOUT_FALLBACK: float = 3600.0
_MAX_DECLARED_BACKEND_TIMEOUT: float = 3600.0
_ABSOLUTE_TTL_MULTIPLIER: int = 2


class TaskQueueConfig(BaseModel):
    """Configuration for task queue and rate limiting.

    Attributes:
        rps_limit: Max requests/sec per user token per replica; ``0`` disables.
        tps_limit: Max input tokens/sec per user token per replica; ``0`` disables.
        window_seconds: Sliding rate-limit window; must be > 0.
        queue_timeout: Max queue wait (seconds).
        execution_timeout: Max execution time (seconds); ``0`` substitutes a
            finite 3600s bound (see ``effective_execution_timeout``).
        enabled: Whether rate limiting is enabled.
        token_cleanup_multiplier: Multiplier for token cleanup threshold.
        token_cleanup_interval: Cleanup task interval (seconds).
        max_input_tokens: Max input tokens per request.
        concurrent_task_limit: Max admitted concurrent compute tasks per replica.
        inline_fast_path_timeout: Submit-side poll bound (seconds) for one-round-trip
            control-plane ops; must remain < Long_Poll_Window.
    """

    model_config = ConfigDict(extra='forbid')

    rps_limit: float = Field(default=100.0, ge=0)
    tps_limit: float = Field(default=16000.0, ge=0)
    window_seconds: float = Field(default=1.0, gt=0)
    queue_timeout: float = Field(default=300.0, ge=0)
    execution_timeout: float = Field(default=1800.0, ge=0)
    enabled: bool = True
    token_cleanup_multiplier: float = Field(default=10.0, ge=0)
    token_cleanup_interval: float = Field(default=60.0, ge=0)
    max_input_tokens: int = Field(default=16000, ge=1)
    concurrent_task_limit: int = Field(default=128, ge=1)
    inline_fast_path_timeout: float = Field(default=0.05, gt=0)

    @property
    def effective_execution_timeout(self) -> float:
        """Return the single execution time bound used by all queue paths."""
        if self.execution_timeout > 0:
            return self.execution_timeout
        return _ZERO_EXECUTION_TIMEOUT_FALLBACK

    def absolute_future_ttl(self, collect_width: int) -> float:
        """Return a conservative lifetime for a non-terminal future record."""
        ray_timeout = max(self.effective_execution_timeout, _MAX_DECLARED_BACKEND_TIMEOUT)
        resource_bound = max(1, collect_width) * ray_timeout
        return _ABSOLUTE_TTL_MULTIPLIER * (self.queue_timeout + resource_bound)

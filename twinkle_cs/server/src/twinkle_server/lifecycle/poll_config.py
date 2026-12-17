# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single declaration point for the retrieve long-poll window and poll interval; both retrieve endpoints must read
timing from here.
"""
from __future__ import annotations

import os

from twinkle.utils.logger import get_logger

logger = get_logger()

# Assumed ingress idle-connection limit; only the warn threshold in long_poll_window(),
# not used in any decision logic.
_ASSUMED_GATEWAY_IDLE_LIMIT = 60.0

# Default window: below the assumed gateway limit (60) and the client HTTP timeout (90).
_DEFAULT_LONG_POLL_TIMEOUT = 30.0

# Fixed poll interval for BOTH retrieve endpoints (env ``TWINKLE_POLL_INTERVAL``);
# neither endpoint may read ``os.environ`` on its own.
# 0.05s rather than 0.5s: clip_grad_and_step takes 69-81ms, just past the 50ms inline window, so a
# 0.5s tick cost ~0.72s of pure notification delay per step. Fixed beats backoff (~22% slower per step).
_DEFAULT_POLL_INTERVAL = 0.05

# Last window value warned about, keyed on value so a changed misconfiguration warns
# again; the warning is de-duplicated because this runs on every retrieve request.
_warned_window: float | None = None


def long_poll_window() -> float:
    """Return the long-poll window in seconds (env ``TWINKLE_LONG_POLL_TIMEOUT``, re-read per call).

    Warns once per configured value when it reaches the assumed gateway idle limit:
    a window past the gateway's limit may be cut off mid-request.
    """
    global _warned_window
    value = float(os.environ.get('TWINKLE_LONG_POLL_TIMEOUT', str(_DEFAULT_LONG_POLL_TIMEOUT)))
    if value >= _ASSUMED_GATEWAY_IDLE_LIMIT and value != _warned_window:
        _warned_window = value
        logger.warning(
            '[poll_config] TWINKLE_LONG_POLL_TIMEOUT=%.1fs is >= the assumed gateway idle limit '
            '(%.1fs). The retrieve endpoint is served through the gateway too, so a window this '
            'large may be cut off mid-request. Lower it or confirm your gateway idle limit.', value,
            _ASSUMED_GATEWAY_IDLE_LIMIT)
    return value


def retrieve_poll_interval() -> float:
    """Fixed poll interval shared by both retrieve endpoints (env ``TWINKLE_POLL_INTERVAL``)."""
    return float(os.environ.get('TWINKLE_POLL_INTERVAL', str(_DEFAULT_POLL_INTERVAL)))

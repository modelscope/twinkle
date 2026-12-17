# Copyright (c) ModelScope Contributors. All rights reserved.
"""Correlation key constants; all attributes share the ``twinkle.`` prefix."""
from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from typing import Any

PREFIX = 'twinkle.'

SESSION_ID = f'{PREFIX}session_id'
MODEL_ID = f'{PREFIX}model_id'
REPLICA_ID = f'{PREFIX}replica_id'
TENANT_FINGERPRINT = f'{PREFIX}tenant_fingerprint'
TRAINING_ID = f'{PREFIX}training_id'
TASK_ID = f'{PREFIX}task_id'
SAMPLING_SESSION_ID = f'{PREFIX}sampling_session_id'
BASE_MODEL = f'{PREFIX}base_model'


def telemetry_node() -> str:
    return os.getenv('NODE_NAME') or socket.gethostname()


def set_correlation_attrs(span: Any, values: Mapping[str, Any] | None) -> None:
    """Attach correlation attributes to ``span``, skipping None values; a no-op for
    NoOp spans returned when the OTEL SDK is not installed."""
    if not values or span is None:
        return
    setter = getattr(span, 'set_attribute', None)
    if setter is None:
        return
    for key, value in values.items():
        if value is None:
            continue
        setter(key, value)

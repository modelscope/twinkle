# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from twinkle_server.telemetry.metrics import METERED_TASK_TYPES, MetricsRegistry
from typing import Any

_OPERATIONS = METERED_TASK_TYPES | {'asample', 'session_heartbeat', 'retrieve_future'}


def create_metrics_middleware(deployment: str) -> Callable:
    """Return a FastAPI ``http`` middleware that records request metrics.

    FastAPI executes middleware in LIFO order, so register metrics LAST (outermost)
    for its latency observation to cover tracing and authentication.
    """

    async def metrics_middleware(request: Any, call_next: Callable) -> Any:
        request.state.metrics_deployment = deployment
        start = time.monotonic()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        except asyncio.CancelledError:
            status = None
            raise
        finally:
            if status is not None:
                elapsed = time.monotonic() - start
                route_name = request.path_params.get('endpoint') or getattr(request.scope.get('route'), 'name', None)
                operation = route_name if route_name in _OPERATIONS else 'request'
                tags = {'deployment': deployment, 'method': request.method, 'operation': operation}
                if base_model := getattr(request.state, 'base_model', None):
                    tags['base_model'] = base_model
                m = MetricsRegistry.get()
                request_tags = {**tags, 'status': str(status)}
                if status == 429:
                    request_tags['response_origin'] = ('forwarded'
                                                       if getattr(request.state, 'forwarded_429', False) else 'local')
                m.requests_total.add(1, attributes=request_tags)
                m.request_duration_seconds.record(elapsed, attributes=tags)

    return metrics_middleware

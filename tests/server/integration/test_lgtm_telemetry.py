# Copyright (c) ModelScope Contributors. All rights reserved.
"""Requires a reachable LGTM stack (cd cookbook/observability && docker compose up -d).

Endpoints via TWINKLE_TEST_OTLP_ENDPOINT / TWINKLE_TEST_GRAFANA_URL; skips when unreachable.
"""
from __future__ import annotations

import asyncio
import httpx
import json
import os
import pytest
import socket
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from pathlib import Path

OTLP_ENDPOINT = os.environ.get('TWINKLE_TEST_OTLP_ENDPOINT', 'http://localhost:4317')
GRAFANA_URL = os.environ.get('TWINKLE_TEST_GRAFANA_URL', 'http://localhost:3000')


def _tcp_open(url: str, timeout: float = 1.0) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or 'localhost'
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _grafana_ready() -> bool:
    if not _tcp_open(GRAFANA_URL):
        return False
    try:
        return httpx.get(f'{GRAFANA_URL}/api/health', timeout=2.0).status_code == 200
    except Exception:
        return False


_BACKEND_UP = _tcp_open(OTLP_ENDPOINT) and _grafana_ready()

pytestmark = pytest.mark.skipif(
    not _BACKEND_UP,
    reason=(f'LGTM stack not reachable. OTLP at {OTLP_ENDPOINT}, Grafana at {GRAFANA_URL}. '
            'Start with `cd cookbook/observability && docker compose up -d`.'),
)

# ---------- shared OTLP helpers ------------------------------------------ #


def _force_replace_global_providers(tracer_provider, meter_provider) -> None:
    """Force-replace the global OTel providers even if another test already set them.

    OTel's setter is one-shot per process and proxy meters cache the parent provider,
    so reset the Once guards and clear the meter cache to rebind to the new provider.
    """
    from opentelemetry import metrics, trace
    from opentelemetry.util._once import Once

    trace._TRACER_PROVIDER_SET_ONCE = Once()  # type: ignore[attr-defined]
    trace._TRACER_PROVIDER = None  # type: ignore[attr-defined]
    trace.set_tracer_provider(tracer_provider)

    metrics._METER_PROVIDER_SET_ONCE = Once()  # type: ignore[attr-defined]
    metrics._METER_PROVIDER = None  # type: ignore[attr-defined]
    # Proxy meters cache the parent provider; clear _meters so the next
    # get_meter() rebinds to the new provider instead of the dead one.
    _proxy = getattr(metrics, '_PROXY_METER_PROVIDER', None)
    if _proxy is not None and hasattr(_proxy, '_meters'):
        try:
            _proxy._meters.clear()
        except Exception:
            pass
    metrics.set_meter_provider(meter_provider)


@contextmanager
def _telemetry_session(service_name: str, *, export_interval_ms: int = 1000):
    """Initialize a fresh OTLP pipeline; flush + shutdown at exit.

    Shutdown (not just flush) is required: a lingering PeriodicExportingMetricReader
    thread from a prior test races the next exporter and drops its metric stream.
    """
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({'service.name': service_name})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=OTLP_ENDPOINT)))

    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=OTLP_ENDPOINT),
        export_interval_millis=export_interval_ms,
    )
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])

    _force_replace_global_providers(tracer_provider, meter_provider)
    try:
        yield service_name
    finally:
        for prov in (tracer_provider, meter_provider):
            try:
                prov.force_flush(timeout_millis=5000)
            except Exception:
                pass
            try:
                prov.shutdown()
            except Exception:
                pass


def _query_trace(trace_id_hex: str, attempts: int = 30, delay: float = 1.0) -> dict | None:
    """Poll Tempo via Grafana's datasource proxy until the trace appears."""
    url = f'{GRAFANA_URL}/api/datasources/proxy/uid/tempo/api/traces/{trace_id_hex}'
    for _ in range(attempts):
        try:
            r = httpx.get(url, timeout=5.0)
            if r.status_code == 200 and r.json().get('batches'):
                return r.json()
        except Exception:
            pass
        time.sleep(delay)
    return None


def _spans_in_trace(payload: dict) -> list[dict]:
    out: list[dict] = []
    for batch in payload.get('batches', []):
        for scope in batch.get('scopeSpans', []):
            for span in scope.get('spans', []):
                out.append({
                    'name': span.get('name'),
                    'attributes': {
                        a['key']: a.get('value', {}).get('stringValue')
                        for a in span.get('attributes', [])
                    },
                })
    return out


def _query_mimir_instant(promql: str,
                         attempts: int = 30,
                         delay: float = 1.0,
                         *,
                         require_data: bool = False) -> list | None:
    """Issue a PromQL instant query through Grafana's datasource proxy.

    require_data=True keeps polling through success-but-empty replies (OTLP push to
    Mimir scrape lag); otherwise the first successful response wins (syntax checks).
    """
    url = f'{GRAFANA_URL}/api/datasources/proxy/uid/prometheus/api/v1/query'
    last_result: list | None = None
    for _ in range(attempts):
        try:
            r = httpx.get(url, params={'query': promql}, timeout=5.0)
            if r.status_code == 200:
                payload = r.json()
                if payload.get('status') == 'success':
                    result = payload['data']['result']
                    if not require_data or result:
                        return result
                    last_result = result
        except Exception:
            pass
        time.sleep(delay)
    return last_result


# ---------- active_sessions does not inflate by deployment-count --------- #
# Metric test must run before the trace test: shut-down OTLP trace state drops later metric exports.


@pytest.mark.asyncio
async def test_active_sessions_no_4x_inflation() -> None:
    """Four ``ServerState`` instances + 5 sessions ⇒ Mimir reads 5, not 20."""
    from twinkle_server.state import ServerState
    from twinkle_server.state.backend.memory_backend import RayActorBackend
    from twinkle_server.telemetry import MetricsRegistry

    MetricsRegistry._instance = None
    service = f'twinkle-test-inflation-{uuid.uuid4().hex[:6]}'
    with _telemetry_session(service, export_interval_ms=500):
        # Re-create the registry under the fresh meter provider.
        MetricsRegistry._instance = None
        backend = RayActorBackend()
        instances = [
            ServerState(backend=backend, cleanup_interval=600.0, metrics_update_interval=0.2) for _ in range(4)
        ]
        try:
            for s in instances:
                await s.start_cleanup_task()
            for _ in range(5):
                await instances[0].create_session({})
            await asyncio.sleep(3.0)  # let leader publish + OTLP export
            # Filter by service to avoid contamination; require_data=True polls
            # through the OTLP-push-to-Mimir-scrape lag instead of empty replies.
            result = _query_mimir_instant(
                f'sum(twinkle_sessions_active{{job=~".*{service}.*",service_name="{service}"}})'
                f' or twinkle_sessions_active{{service_name="{service}"}}',
                require_data=True,
            )
            assert result is not None, 'Mimir did not respond'
            # Pick the highest-numbered value across the result list; we expect 5.
            values = [int(float(s['value'][1])) for s in result if 'value' in s]
            assert values and max(values) == 5, (f'expected gauge to read 5, got {values} from {result}')
        finally:
            for s in instances:
                await s.stop_cleanup_task()
            MetricsRegistry._instance = None


# ---------- trace correlation visible end-to-end ------------------------- #


def test_business_span_with_correlation_visible_e2e() -> None:
    """A business span with twinkle.session_id / twinkle.model_id is retrievable from Tempo via OTLP."""
    from opentelemetry import trace

    from twinkle_server.telemetry.correlation import MODEL_ID, SESSION_ID
    from twinkle_server.telemetry.tracing import traced_operation

    service = f'twinkle-test-trace-{uuid.uuid4().hex[:6]}'
    session_id = f'sess-{uuid.uuid4().hex[:8]}'
    model_id = f'mid-{uuid.uuid4().hex[:8]}'

    with _telemetry_session(service):
        tracer = trace.get_tracer('twinkle.test.trace')
        with tracer.start_as_current_span('integration.parent') as parent:
            with traced_operation(
                    'server_state.register_model',
                    attrs={
                        SESSION_ID: session_id,
                        MODEL_ID: model_id
                    },
            ):
                pass
            trace_id_hex = format(parent.get_span_context().trace_id, '032x')

    payload = _query_trace(trace_id_hex)
    assert payload is not None, f'trace {trace_id_hex} not found in Tempo'
    attrs = [s['attributes'] for s in _spans_in_trace(payload)]
    assert any(a.get(SESSION_ID) == session_id for a in attrs), attrs
    assert any(a.get(MODEL_ID) == model_id for a in attrs), attrs


# ---------- dashboard panel queries evaluate against Mimir --------------- #

_DASHBOARD_PATH = (
    Path(__file__).resolve().parents[3] / 'cookbook' / 'observability' / 'grafana' / 'dashboards'
    / 'twinkle-overview.json')


def _panel_query_strings() -> list[tuple[str, str]]:
    """Return ``(panel_title, expr)`` pairs for every panel target."""
    if not _DASHBOARD_PATH.exists():
        return []
    payload = json.loads(_DASHBOARD_PATH.read_text())
    out: list[tuple[str, str]] = []
    for panel in payload.get('panels', []):
        title = panel.get('title', '<no title>')
        for target in panel.get('targets', []):
            expr = target.get('expr')
            if expr:
                out.append((title, expr))
    return out


@pytest.mark.parametrize('title,expr', _panel_query_strings())
def test_dashboard_panel_queries_evaluate(title: str, expr: str) -> None:
    """Every dashboard panel target must POST cleanly to Mimir.

    Empty results are fine (panels need real workloads); only query parsing is checked.
    """
    url = f'{GRAFANA_URL}/api/datasources/proxy/uid/prometheus/api/v1/query'
    r = httpx.get(url, params={'query': expr}, timeout=5.0)
    assert r.status_code == 200, f'panel {title!r} query {expr!r} returned {r.status_code}: {r.text}'
    payload = r.json()
    assert payload.get('status') == 'success', (f'panel {title!r} query {expr!r} failed: {payload}')

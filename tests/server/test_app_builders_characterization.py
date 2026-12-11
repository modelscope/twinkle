# Copyright (c) ModelScope Contributors. All rights reserved.
"""Freeze each builder's observable contract: route inventory, auth middleware effect and
deployment name; assert external behaviour only, without a live Ray Serve cluster."""
from __future__ import annotations

import inspect
import json
import pytest
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient
from pathlib import Path
from types import SimpleNamespace

# ----- committed route inventory (route-set oracle) ------------------------ #

_BASELINE = json.loads((Path(__file__).parent / 'contract' / 'client_api_routes.json').read_text())

_HTTP_METHODS = {'GET', 'POST', 'PUT', 'PATCH', 'DELETE'}


def _route_set(app: FastAPI) -> set[tuple[str, str]]:
    """(path, method) pairs of the OpenAPI surface; doc routes and auto-added
    HEAD/OPTIONS methods are excluded, matching the contract harness extraction."""
    spec = get_openapi(title='c', version='0', routes=app.routes)
    pairs: set[tuple[str, str]] = set()
    for path, ops in (spec.get('paths') or {}).items():
        for method in ops:
            if method.upper() in _HTTP_METHODS:
                pairs.add((path, method.upper()))
    return pairs


def _baseline_route_set(app_name: str) -> set[tuple[str, str]]:
    return {(path, method) for method, path in (route.split(' ', 1) for route in _BASELINE[app_name])}


# ----- builder capture ----------------------------------------------------- #


class _CaptureResult:

    def __init__(self) -> None:
        self.app: FastAPI | None = None
        self.deployment_name: str | None = None


def _capture_builder(monkeypatch, build_callable, *args, **kwargs) -> _CaptureResult:
    """Invoke a real builder with serve.ingress/serve.deployment stubbed in app_scaffold,
    capturing the FastAPI app and deployment name without touching a live cluster."""
    result = _CaptureResult()

    def fake_ingress(app):
        result.app = app

        def _decorate(cls):
            return cls

        return _decorate

    def fake_deployment(*d_args, **d_kwargs):
        result.deployment_name = d_kwargs.get('name') or (d_args[0] if d_args else None)

        def _decorate(cls):

            class _Bound:

                def options(self, **_opts):
                    return self

                def bind(self, *args, **kwargs):
                    inspect.signature(cls).bind(*args, **kwargs)
                    return self

            return _Bound()

        return _decorate

    from twinkle_server import deployment as app_scaffold

    monkeypatch.setattr(app_scaffold.serve, 'ingress', fake_ingress)
    monkeypatch.setattr(app_scaffold.serve, 'deployment', fake_deployment)
    build_callable(*args, **kwargs)
    assert result.app is not None, 'builder did not call serve.ingress(app)'
    return result


# ----- per-builder expectations -------------------------------------------- #


def test_gateway_builder_characterization(monkeypatch) -> None:
    from ray import serve
    from twinkle_server.gateway import app as gateway_mod

    gateway = SimpleNamespace(api_key='t', route_prefix='')
    monkeypatch.setattr(serve, 'get_replica_context', lambda: SimpleNamespace(
        servable_object=gateway, replica_id=SimpleNamespace(unique_id='replica-test')))
    res = _capture_builder(
        monkeypatch,
        gateway_mod.build_gateway_app,
        deploy_options={},
    )
    assert res.deployment_name == 'GatewayServer'
    assert _route_set(res.app) == _baseline_route_set('gateway')
    assert TestClient(res.app).post('/twinkle/create_session', json={}).status_code == 401
    _assert_auth_middleware_effect(res.app)
    _assert_middleware_lifo_order(res.app, expect_cleanup=True, expect_api_key=True)


def test_model_builder_characterization(monkeypatch) -> None:
    from twinkle_server.model import app as model_mod

    res = _capture_builder(
        monkeypatch,
        model_mod.build_model_app,
        model_id='m',
        nproc_per_node=1,
        device_group={},
        device_mesh={},
        deploy_options={},
        backend='mock',
    )
    assert res.deployment_name == 'ModelManagement'
    assert _route_set(res.app) == _baseline_route_set('model')
    _assert_auth_middleware_effect(res.app)
    _assert_middleware_lifo_order(res.app, expect_cleanup=False, expect_replica_id=True)


def test_sampler_builder_characterization(monkeypatch) -> None:
    from twinkle_server.sampler import app as sampler_mod

    res = _capture_builder(
        monkeypatch,
        sampler_mod.build_sampler_app,
        model_id='m',
        nproc_per_node=1,
        device_group={},
        device_mesh={},
        deploy_options={},
        sampler_type='mock',
        enable_router_replay=True,
    )
    assert res.deployment_name == 'SamplerManagement'
    assert _route_set(res.app) == _baseline_route_set('sampler')
    _assert_auth_middleware_effect(res.app)
    _assert_middleware_lifo_order(res.app, expect_cleanup=False, expect_replica_id=True)


def test_processor_builder_characterization(monkeypatch) -> None:
    from twinkle_server.processor import app as processor_mod

    res = _capture_builder(
        monkeypatch,
        processor_mod.build_processor_app,
        ncpu_proc_per_node=1,
        device_group={},
        device_mesh={},
        deploy_options={},
    )
    assert res.deployment_name == 'ProcessorManagement'
    assert _route_set(res.app) == _baseline_route_set('processor')
    _assert_auth_middleware_effect(res.app)
    _assert_middleware_lifo_order(res.app, expect_cleanup=False)


def test_data_plane_builder_characterization(monkeypatch) -> None:
    from twinkle_server.data_plane import app as data_plane_mod

    res = _capture_builder(
        monkeypatch,
        data_plane_mod.build_data_plane_app,
        deploy_options={},
    )
    assert res.deployment_name == 'DataPlaneManagement'
    assert _route_set(res.app) == _baseline_route_set('data_plane')
    _assert_auth_middleware_effect(res.app)
    _assert_middleware_lifo_order(res.app, expect_cleanup=False)


def test_data_plane_builder_rejects_multiple_replicas() -> None:
    from twinkle_server.data_plane import app as data_plane_mod

    with pytest.raises(ValueError, match='exactly one replica'):
        data_plane_mod.build_data_plane_app(
            deploy_options={'num_replicas': 2},
        )


# ----- black-box middleware-effect oracle ---------------------------------- #


def _assert_auth_middleware_effect(app: FastAPI) -> None:
    """A non-/healthz POST with a Bearer token but no x-request-id header must be
    rejected with 400 by verify_token before reaching any handler."""
    client = TestClient(app)

    # Find a non-healthz POST route from the registered set.
    target = None
    for path, method in sorted(_route_set(app)):
        if method == 'POST' and not path.endswith('/healthz'):
            target = path
            break
    assert target is not None, 'no POST route to probe'

    # Skip path-parameterized routes (would 404 on a literal request before the
    # body is parsed); pick a static path.
    if '{' in target:
        static = [p for p, m in sorted(_route_set(app)) if m == 'POST' and '{' not in p and not p.endswith('/healthz')]
        if static:
            target = static[0]

    resp = client.post(
        target, headers={'Authorization': 'Bearer t', 'Twinkle-Authorization': 'Bearer t'}, json={})
    # verify_token rejects the missing request ID header with 400 before the handler
    # runs (without it the request would fail differently, typically 422/500).
    assert resp.status_code == 400, (
        f'expected 400 from verify_token for {target!r}, got {resp.status_code}: {resp.text[:200]}')
    assert 'x-request-id' in resp.text


# ----- middleware ordering oracle (metrics outermost → tracing → auth) ----- #


def _registered_http_middleware_names(app: FastAPI) -> list[str]:
    """Dispatch-function names of the app's HTTP middlewares, outermost first
    (Starlette prepends each new middleware to user_middleware)."""
    names: list[str] = []
    for mw in app.user_middleware:
        dispatch = mw.kwargs.get('dispatch') if hasattr(mw, 'kwargs') else None
        if dispatch is None and len(getattr(mw, 'args', ())) >= 1:
            # Starlette historically stored the dispatch positionally.
            dispatch = mw.args[0]
        if dispatch is not None:
            names.append(getattr(dispatch, '__name__', repr(dispatch)))
    return names


def _assert_middleware_lifo_order(app: FastAPI,
                                  *,
                                  expect_cleanup: bool,
                                  expect_replica_id: bool = False,
                                  expect_api_key: bool = False) -> None:
    """user_middleware is ordered outermost -> innermost; inject_replica_id (model/sampler)
    and require_api_key (gateway) wrap the scaffold stack outermost when enabled."""
    names = _registered_http_middleware_names(app)
    expected = []
    if expect_api_key:
        expected.append('require_api_key')
    if expect_replica_id:
        expected.append('inject_replica_id')
    expected.extend(['metrics_middleware', 'tracing_middleware', 'verify_token'])
    expected.append('catch_unhandled_exceptions')
    if expect_cleanup:
        expected.append('ensure_state_cleanup_started')
    assert names == expected, (f'middleware ordering mismatch — expected (outermost→innermost) '
                               f'{expected!r}, got {names!r}')

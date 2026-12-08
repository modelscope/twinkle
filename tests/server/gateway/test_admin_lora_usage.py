# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import logging

import pydantic
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from twinkle_server.cli.app import app as cli_app
from twinkle_server.config.application_spec import ServerArgs
from twinkle_server.deployment import build_deployment_app
from twinkle_server.gateway.app import GatewayServer
from twinkle_server.gateway.openai_handlers import _register_api_key_gate
from twinkle_server.gateway.twinkle_handlers import _register_gateway_twinkle_routes
from twinkle_server.identity import USER_ID_KEY_ENV, tenant_fingerprint


def _build_gateway_test_app(gateway: object) -> TestClient:
    def register_routes(app, _get_self):
        _register_gateway_twinkle_routes(app, lambda: gateway)
        _register_api_key_gate(app, lambda: gateway)

    app = build_deployment_app('GatewayTest', register_routes)
    return TestClient(app)


def _make_gateway(*, admin_token: str | None = None, api_key: str | None = None, usage_fn=None):
    gw = GatewayServer.__new__(GatewayServer)
    gw.admin_token = admin_token
    gw.api_key = api_key
    gw.route_prefix = '/api/v1'
    gw._training_model_names = frozenset({'small'})
    if usage_fn is not None:
        gw.get_lora_usage = usage_fn
    return gw


def test_admin_lora_usage_returns_403_when_admin_token_not_configured():
    client = _build_gateway_test_app(_make_gateway(admin_token=None))
    assert client.get('/twinkle/admin/lora_usage').status_code == 403
    assert client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer anything'}).status_code == 403


def test_admin_lora_usage_returns_403_for_missing_or_wrong_token():
    client = _build_gateway_test_app(_make_gateway(admin_token='ops-secret', api_key='deploy-key'))
    assert client.get('/twinkle/admin/lora_usage').status_code == 403
    assert client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Basic ops-secret'}).status_code == 403
    assert client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer wrong'}).status_code == 403
    # Deployment api_key must not grant access to admin routes.
    assert client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer deploy-key'}).status_code == 403


@pytest.mark.asyncio
async def test_admin_lora_usage_returns_controller_snapshot_independent_of_api_key(monkeypatch, caplog):
    from tests.server.state.fake_backend import FakeBackend
    from tests.server.training.helpers import create, setup

    monkeypatch.setenv(USER_ID_KEY_ENV, 'hmac-secret-key')
    controller, state, _, _ = await setup(backend=FakeBackend(), max_replicas=2)
    try:
        await create(controller, state, 'u1', token='user-token-1')
        await create(controller, state, 'u2', token='user-token-2')

        # Build gateway with a DIFFERENT deployment api_key and admin_token.
        gw = _make_gateway(admin_token='ops-secret-token', api_key='deploy-api-key', usage_fn=controller.lora_usage)
        client = _build_gateway_test_app(gw)

        with caplog.at_level(logging.DEBUG):
            # No x-request-id header required for admin operational calls.
            resp = client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer ops-secret-token'})

        assert resp.status_code == 200
        body = resp.json()
        pools = {(p['base_model'], p['mode']): p for p in body['pools']}
        assert pools[('small', 'lora')] == {
            'base_model': 'small',
            'mode': 'lora',
            'max_loras': 10,
            'used_loras': 2,
            'free_loras': 8,
            'tenants': {
                tenant_fingerprint('user-token-1'): 1,
                tenant_fingerprint('user-token-2'): 1,
            },
        }
        assert pools[('small-full', 'full')] == {
            'base_model': 'small-full',
            'mode': 'full',
            'max_loras': None,
            'used_loras': 0,
            'free_loras': None,
            'tenants': {},
        }
        assert 'user-token-1' not in resp.text
        assert 'user-token-2' not in resp.text
        assert 'ops-secret-token' not in caplog.text
    finally:
        await controller.shutdown()


def test_admin_lora_usage_returns_503_when_user_id_key_unconfigured(monkeypatch):
    monkeypatch.delenv(USER_ID_KEY_ENV, raising=False)
    gw = _make_gateway(admin_token='ops-secret')
    client = _build_gateway_test_app(gw)
    resp = client.get('/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer ops-secret'})
    assert resp.status_code == 503


def test_admin_lora_usage_handles_empty_training_catalog_and_missing_controller(monkeypatch):
    monkeypatch.setenv(USER_ID_KEY_ENV, 'hmac-secret-key')

    gw_empty = _make_gateway(admin_token='ops-secret')
    gw_empty._training_model_names = frozenset()
    resp = _build_gateway_test_app(gw_empty).get(
        '/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer ops-secret'})
    assert resp.status_code == 200
    assert resp.json() == {'pools': []}

    gw_missing = _make_gateway(admin_token='ops-secret')
    monkeypatch.setattr('ray.is_initialized', lambda: False)
    resp = _build_gateway_test_app(gw_missing).get(
        '/twinkle/admin/lora_usage', headers={'Authorization': 'Bearer ops-secret'})
    assert resp.status_code == 503


def test_server_args_and_cli_admin_token(tmp_path, monkeypatch):
    assert ServerArgs(admin_token='ops-secret').admin_token == 'ops-secret'
    with pytest.raises(pydantic.ValidationError):
        ServerArgs(admin_token='')

    cfg_path = tmp_path / 'server.yaml'
    cfg_path.write_text(
        'applications:\n'
        '  - name: gateway\n'
        '    import_path: server\n'
        '    route_prefix: /api/v1\n'
    )
    captured = {}

    def fake_launch_server(*, config, ray_namespace):
        captured['config'] = config

    monkeypatch.setattr('twinkle_server.launcher.launch_server', fake_launch_server)
    result = CliRunner().invoke(cli_app, ['launch', '--config', str(cfg_path), '--admin_token', 'cli-secret'])
    assert result.exit_code == 0, result.output
    assert captured['config'].applications[0].args.admin_token == 'cli-secret'

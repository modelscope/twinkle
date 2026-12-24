# Copyright (c) ModelScope Contributors. All rights reserved.
"""The tinker /retrieve_future wire contract (try_again / {error, category} / bare result)
must stay unchanged; it shares the poll_config window but keeps its own wire shape.
"""
from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.server.state.fake_backend import future_state
from twinkle_server.gateway.tinker_handlers import _register_gateway_tinker_routes


def _client(record):
    app = FastAPI()
    state = future_state(record)
    _register_gateway_tinker_routes(app, lambda: SimpleNamespace(state=state))
    return TestClient(app)


def test_try_again_shape_for_non_terminal(monkeypatch):
    monkeypatch.setenv('TWINKLE_LONG_POLL_TIMEOUT', '0.2')
    monkeypatch.setenv('TWINKLE_POLL_INTERVAL', '0.05')
    resp = _client({'status': 'running', 'queue_state': 'active'}).post(
        '/retrieve_future', json={'request_id': 'r'})
    assert resp.status_code == 200
    assert resp.json()['type'] == 'try_again'


def test_error_category_shape_for_failed():
    record = {
        'status': 'failed',
        'failure': {
            'reason_code': 'internal_error',
            'message': 'boom',
            'attribution': 'server',
        },
    }
    resp = _client(record).post('/retrieve_future', json={'request_id': 'r'})
    assert resp.status_code == 200
    body = resp.json()
    assert body['error'] == 'boom'
    assert body['category'] == 'server'
    assert 'type' not in body


def test_bare_result_shape_for_completed():
    resp = _client({'status': 'completed', 'result': {'foo': 'bar'}}).post(
        '/retrieve_future', json={'request_id': 'r'})
    assert resp.status_code == 200
    assert resp.json() == {'foo': 'bar'}

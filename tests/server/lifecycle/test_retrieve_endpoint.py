# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.server.state.fake_backend import future_state
from twinkle_server.deployment import twinkle_server_error_handler
from twinkle_server.exceptions import TwinkleServerError
from twinkle_server.gateway.twinkle_handlers import _register_gateway_twinkle_routes


def _client(record) -> TestClient:
    app = FastAPI()
    app.add_exception_handler(TwinkleServerError, twinkle_server_error_handler)
    state = future_state(record)
    _register_gateway_twinkle_routes(app, lambda: SimpleNamespace(state=state))
    return TestClient(app)


def test_completed_with_null_result_returns_200_and_null(monkeypatch):
    """Completed + result=None is 200 with result null, not 500."""
    client = _client({'status': 'completed', 'result': None})
    resp = client.post('/twinkle/retrieve_future', json={'request_id': 'req-1'})
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'completed'
    assert body['result'] is None
    assert body['error'] is None


def test_domain_failure_returns_200_and_valid_envelope():
    client = _client({
        'status': 'failed',
        'failure': {
            'reason_code': 'internal_error',
            'message': 'boom',
            'attribution': 'server',
        },
    })
    resp = client.post('/twinkle/retrieve_future', json={'request_id': 'req-2'})
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'failed'
    assert body['result'] is None
    assert body['error']['error'] == 'boom'
    assert body['error']['category'] == 'server'
    assert body['error']['error_code'] == 500
    assert body['error']['request_id'] == 'req-2'


def test_always_missing_record_404s_only_after_the_full_window(monkeypatch):
    """A request_id that never appears returns 404, and only after waiting a window."""
    monkeypatch.setenv('TWINKLE_LONG_POLL_TIMEOUT', '0.3')
    client = _client(None)
    start = time.monotonic()
    resp = client.post('/twinkle/retrieve_future', json={'request_id': 'ghost'})
    waited = time.monotonic() - start
    assert resp.status_code == 404
    assert 'ghost' in resp.json()['error']
    assert resp.json()['category'] == 'user'
    assert resp.json()['error_code'] == 404
    # It must fold the missing record into the wait loop, not short-circuit.
    assert waited >= 0.3


def test_terminal_record_returns_immediately(monkeypatch):
    """A record already terminal must not wait out the window."""
    monkeypatch.setenv('TWINKLE_LONG_POLL_TIMEOUT', '30')
    client = _client({'status': 'completed', 'result': {'ok': True}})
    start = time.monotonic()
    resp = client.post('/twinkle/retrieve_future', json={'request_id': 'req-5'})
    waited = time.monotonic() - start
    assert resp.status_code == 200
    assert resp.json()['result'] == {'ok': True}
    assert waited < 5.0

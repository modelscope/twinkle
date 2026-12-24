# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from tinker.types import RequestFailedResponse

from tests.server.state.fake_backend import future_state
from twinkle_server.gateway.tinker_handlers import _register_gateway_tinker_routes


def test_retrieve_future_returns_parseable_error_payload():
    app = FastAPI()
    state = future_state({
        'status': 'failed',
        'failure': {
            'reason_code': 'execution_timeout',
            'message': 'backend timed out',
            'attribution': 'server',
        },
    })
    _register_gateway_tinker_routes(app, lambda: SimpleNamespace(state=state))

    response = TestClient(app).post('/retrieve_future', json={'request_id': 'req-1'})

    assert response.status_code == 200
    body = response.json()
    assert body['error_code'] == 504
    assert body['request_id'] == 'req-1'
    parsed = RequestFailedResponse.model_validate(body)
    assert parsed.category.value == 'server'

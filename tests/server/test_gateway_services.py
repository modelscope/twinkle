# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from twinkle_server.exceptions import ResourceNotFoundError
from twinkle_server.gateway import use_cases as services


class _State:

    async def assert_future_owner(self, request_id, token):
        return None

    def __init__(self, records):
        self.records = list(records)

    async def get_future(self, request_id):
        return self.records.pop(0)


async def _no_sleep(_seconds):
    return None


def test_poll_future_returns_canonical_terminal_record(monkeypatch):
    monkeypatch.setattr(services, 'long_poll_window', lambda: 10)
    monkeypatch.setattr(services, 'retrieve_poll_interval', lambda: 0)
    monkeypatch.setattr(services.asyncio, 'sleep', _no_sleep)
    state = _State([None, {'status': 'running'}, {'status': 'completed', 'result': None}])

    outcome = asyncio.run(services.poll_future(state, 'request-1'))

    assert outcome.timed_out is False
    assert outcome.record == {'status': 'completed', 'result': None}


def test_poll_future_checks_ownership_even_if_task_appears_during_wait(monkeypatch):
    monkeypatch.setattr(services.asyncio, 'sleep', _no_sleep)
    state = _State([None, {'status': 'completed', 'owner_token': 'owner', 'result': {'revision': 'private'}}])
    with pytest.raises(ResourceNotFoundError):
        asyncio.run(services.poll_future(state, 'upload', owner_token='other'))


def test_gateway_services_do_not_import_protocol_models():
    path = Path(services.__file__)
    tree = ast.parse(path.read_text(), filename=str(path))
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert not any(module == 'tinker.types' or module.startswith('twinkle.protocol.types') for module in imports)


class _FakeGateway:
    """Minimal ``GatewayServer`` stand-in; ``poll_future`` is patched so state is unused."""

    state = _State([])


def _parity_client(monkeypatch, canonical_record):
    """Register both real wire adapters on one app, feeding both the same canonical record."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from twinkle_server.gateway import tinker_handlers, twinkle_handlers

    async def _fixed_poll(_state, _request_id, **_kwargs):
        return services.FuturePollResult(record=canonical_record, timed_out=False)

    app = FastAPI()
    monkeypatch.setattr(tinker_handlers, 'poll_future', _fixed_poll)
    monkeypatch.setattr(twinkle_handlers, 'poll_future', _fixed_poll)
    tinker_handlers._register_gateway_tinker_routes(app, lambda: _FakeGateway())
    twinkle_handlers._register_gateway_twinkle_routes(app, lambda: _FakeGateway())
    return TestClient(app)


def test_same_completed_record_diverges_into_protocol_specific_wire_shapes(monkeypatch):
    """One canonical ``completed`` record -> Tinker raw result vs Twinkle TaskEnvelope."""
    client = _parity_client(monkeypatch, {'status': 'completed', 'result': {'loss': 1.0}})

    tinker_resp = client.post('/retrieve_future', json={'request_id': 'r1'})
    twinkle_resp = client.post('/twinkle/retrieve_future', json={'request_id': 'r1'})

    assert tinker_resp.status_code == 200
    assert twinkle_resp.status_code == 200
    # Tinker returns the raw result payload; Twinkle wraps it in a canonical envelope.
    assert tinker_resp.json() == {'loss': 1.0}
    twinkle_body = twinkle_resp.json()
    assert twinkle_body['request_id'] == 'r1'
    assert twinkle_body['status'] == 'completed'
    assert twinkle_body['result'] == {'loss': 1.0}


def test_completed_null_result_keeps_the_two_protocols_divergent(monkeypatch):
    """The load-bearing difference: null result is a 500 for Tinker but a valid 200 envelope for Twinkle."""
    client = _parity_client(monkeypatch, {'status': 'completed', 'result': None})

    tinker_resp = client.post('/retrieve_future', json={'request_id': 'r1'})
    twinkle_resp = client.post('/twinkle/retrieve_future', json={'request_id': 'r1'})

    assert tinker_resp.status_code == 500
    assert twinkle_resp.status_code == 200
    assert twinkle_resp.json()['status'] == 'completed'


def test_tinker_publish_holds_native_checkpoint_until_transfer_finishes(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    from twinkle.hub import HubOperation
    from twinkle.protocol.types.training import CreateModelRequest, LoraConfig
    from twinkle_server.checkpoint import create_checkpoint_manager

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    from twinkle_server.gateway import tinker_handlers, twinkle_handlers

    token = 'checkpoint-owner'
    monkeypatch.setattr(tinker_handlers, 'get_token_from_request', lambda _: token)
    monkeypatch.setattr(twinkle_handlers, 'get_token_from_request', lambda _: token)
    manager = create_checkpoint_manager(token)
    manager.training_run_manager.save('run', CreateModelRequest(
        base_model='base', lora_config=LoraConfig(rank=4, train_mlp=False)))

    async def write(name, output_dir):
        folder = Path(output_dir, name)
        folder.mkdir()
        (folder / 'weights').write_text('original')
        return str(folder)

    uri, directory = asyncio.run(manager.save_training('run', 'step', write))
    version = Path(directory).resolve()
    hub_api = Mock()
    hub_api.ModelScopeConfig.get_user_info.return_value = ['owner']
    monkeypatch.setitem(sys.modules, 'modelscope.hub.api', hub_api)

    def publish(*, repo_id, folder_path, token, private):
        assert (repo_id, Path(folder_path), private) == ('owner/run_step', version, True)
        assert manager.delete('run', 'weights/step')
        assert Path(folder_path, 'weights').read_text() == 'original'

    monkeypatch.setattr(HubOperation, 'push_to_hub', publish)
    monkeypatch.setattr(_FakeGateway, '_modelscope_config_lock', asyncio.Lock(), raising=False)
    client = _parity_client(monkeypatch, {})
    for prefix, key in (('/twinkle', 'twinkle_path'), ('', 'tinker_path')):
        checkpoints = client.get(f'{prefix}/training_runs/run/checkpoints')
        assert checkpoints.status_code == 200 and checkpoints.json()['checkpoints'][0][key] == uri
        run = client.get(f'{prefix}/training_runs/run')
        assert run.status_code == 200 and run.json()['last_checkpoint'][key] == uri
        queried = client.post(f'{prefix}/weights_info', json={key: uri})
        assert queried.status_code == 200 and queried.json()['lora_rank'] == 4
        if key == 'tinker_path':
            assert queried.json()['train_mlp'] is False
    response = client.post('/training_runs/run/checkpoints/weights/step/publish')
    assert response.status_code == 204
    assert not version.exists()


def test_lora_usage_reports_occupancy_per_api_key():
    """The platform asks which API keys currently hold a LoRA, alongside free capacity."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tests.server.state.fake_backend import FakeBackend
    from twinkle_server.gateway import twinkle_handlers
    from twinkle_server.state.model_manager import ModelManager
    from twinkle_server.state.models import ModelRecord

    models = ModelManager(FakeBackend(), expiration_timeout=300.0)

    async def _seed():
        await models.register_replica('r1', max_loras=3)
        await models.add('m1', ModelRecord(token='key-training', replica_id='r1'))

    asyncio.run(_seed())

    class _Gateway:
        state = models

    app = FastAPI()
    twinkle_handlers._register_gateway_twinkle_routes(app, lambda: _Gateway())

    resp = TestClient(app).post('/twinkle/lora_usage', json={'tokens': ['key-training', 'key-idle']})

    assert resp.status_code == 200
    assert resp.json() == {
        'max_loras': 3,
        'used_loras': 1,
        'free_loras': 2,
        'usage': {'key-training': 1, 'key-idle': 0},
    }

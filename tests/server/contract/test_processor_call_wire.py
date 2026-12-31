# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from twinkle.dataloader import DataLoader as ServerLoader
from twinkle.protocol.types.model import ForwardRequest
from twinkle_client.dataloader import DataLoader
from twinkle_client.model.multi_lora_transformers import MultiLoraTransformersModel
from twinkle_server.lifecycle.submit import to_backend_inputs
from twinkle_client.http import ClientContext, ClientTransport
from twinkle_server.processor.twinkle_handlers import _register_processor_routes


def _client(resource) -> TestClient:
    processor = SimpleNamespace(
        _ensure_resource_cleanup_started=AsyncMock(),
        assert_resource_exists=lambda _: None,
        resource_dict={'dl': resource},
    )
    app = FastAPI()
    _register_processor_routes(app, lambda: processor)
    return TestClient(app)


def test_next_returns_tensor_fields_as_nested_lists():
    # A lazily encoded Qwen3.5 row keeps its mrope position_ids as a [4, 1, T] tensor.
    batch = [{
        'input_ids': [1, 2, 3],
        'pixel_values': torch.tensor([[0.5]], dtype=torch.float16),
        'position_ids': torch.arange(3).expand(4, 1, 3),
        'mm_token_type_ids': np.zeros(3, dtype=np.int64),
        'length': np.int64(3),
    }]

    def __next__():
        return batch

    __next__._execute = 'first'
    response = _client(SimpleNamespace(__next__=__next__)).post(
        '/twinkle/call', json={'processor_id': 'pid:dl', 'function': '__next__', 'call_kwargs': {}})

    assert response.status_code == 200, response.text
    row = response.json()['result'][0]
    assert 'tensor_fields' not in response.json()
    assert row['pixel_values'] == [[0.5]]
    assert row['position_ids'] == [[[0, 1, 2]]] * 4
    assert row['mm_token_type_ids'] == [0, 0, 0]
    assert row['length'] == 3
    assert row['input_ids'] == [1, 2, 3]


def test_loader_negotiates_packed_tensor_fields_and_decodes_only_listed_paths():
    pixels = torch.tensor([[1., -2.]], dtype=torch.bfloat16)
    payload = {'format': 'twinkle.tensor.v1', 'dtype': 'bfloat16', 'shape': [1, 2], 'data': 'gD8AwA=='}
    metadata = {'input_ids': [1], 'pixel_values': payload}
    source = {'input_ids': [2], 'pixel_values': pixels, 'position_ids': torch.tensor([0])}

    def __next__():
        return [[metadata, source]]

    __next__._execute = 'first'
    resource = object.__new__(ServerLoader)
    resource.__next__ = __next__
    client = _client(resource)

    def post(url, *, headers, data=None, timeout, **kwargs):
        if '/model/' in url:
            if url.endswith('/create'):
                reply = {'training_handles': True, 'tensor_wire_v1': True}
            else:
                if url.endswith('/forward'):
                    body = ForwardRequest.model_validate(json.loads(data))
                    [[_, restored]] = to_backend_inputs(body.inputs)
                    torch.testing.assert_close(restored['pixel_values'], pixels, rtol=0, atol=0)
                reply = {'request_id': 'req-test', 'status': 'completed',
                         'result': {'training_id': 'training-test', 'adapter_name': 'adapter'}
                         if url.endswith('/add_adapter_to_model') else {'result': {}}}
            return SimpleNamespace(ok=True, status_code=200, json=lambda: reply)
        if url.endswith('/create'):
            return SimpleNamespace(ok=True, status_code=200, json=lambda: {'processor_id': 'pid:dl'})
        response = client.post('/twinkle/call', headers=headers, content=data)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['tensor_fields'] == [[[0, 1], 'pixel_values']]
        assert body['result'][0][1]['pixel_values'] == payload
        return SimpleNamespace(ok=True, status_code=200, json=response.json)

    context = ClientContext(base_url='http://server', api_key='test-key')
    transport = ClientTransport(context, session=SimpleNamespace(post=post))
    loader = DataLoader('pid:dataset', transport=transport)
    [[first, second]] = next(loader)
    assert first == metadata
    assert second['position_ids'] == [0]
    torch.testing.assert_close(second['pixel_values'], pixels, rtol=0, atol=0)
    assert source['pixel_values'] is pixels
    model = MultiLoraTransformersModel('base', transport=transport)
    model.add_adapter_to_model('adapter', None)
    model.forward([[first, second]])


def test_other_iterators_ignore_loader_header():
    def __next__():
        return [{'pixel_values': torch.tensor([1.])}]

    __next__._execute = 'first'
    response = _client(SimpleNamespace(__next__=__next__)).post(
        '/twinkle/call', headers={'X-Twinkle-DataLoader-Tensors': 'twinkle.tensor.v1'},
        json={'processor_id': 'pid:dl', 'function': '__next__'})
    assert response.json() == {'result': [{'pixel_values': [1.]}]}


def test_plain_results_pass_through_unchanged():

    def __len__():
        return 27

    __len__._execute = 'first'
    response = _client(SimpleNamespace(__len__=__len__)).post(
        '/twinkle/call', json={'processor_id': 'pid:dl', 'function': '__len__', 'call_kwargs': {}})

    assert response.status_code == 200, response.text
    assert response.json() == {'result': 27}

# Copyright (c) ModelScope Contributors. All rights reserved.

import asyncio
import pytest
from fastapi import FastAPI
from starlette.requests import Request
from tinker import types

from twinkle.data_format import SampledSequence, SampleResponse
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.sampler.tinker_handlers import _register_tinker_sampler_routes
from twinkle_server.sampler.concurrency import SamplerConcurrency


class _DummyState:

    async def get_sampling_session(self, sampling_session_id: str):
        return {
            'base_model': 'mock-model',
            'model_path': None,
        }


class _DummySampler:

    def __init__(self):
        self.adapter_paths = []
        self.sampling_params = []
        self.calls = []

    def set_template(self, *args, **kwargs):
        self.calls.append('set_template')

    def reset_prefix_cache(self):
        self.calls.append('reset_prefix_cache')

    def sample(self, inputs, sampling_params=None, adapter_name='', *, adapter_path=None, **kwargs):
        self.adapter_paths.append(adapter_path)
        self.sampling_params.append(sampling_params)
        return [
            SampleResponse(
                sequences=[SampledSequence(
                    stop_reason='length',
                    tokens=[1, 2],
                    logprobs=[[(1, -0.1)], [(2, -0.2)]],
                )])
        ]


class _DummyManagement:

    def __init__(self):
        self.model_id = 'mock-model'
        self.state = _DummyState()
        self.sampler = _DummySampler()
        self.sampling_guard = SamplerConcurrency()

    async def _on_request_start(self, request):
        return 'EMPTY_TOKEN'

    async def schedule_concurrent_task(self, task, **kwargs):
        return await task()

    async def call_backend(self, fn, /, *args, **kwargs):
        return fn(*args, **kwargs)

@pytest.mark.asyncio
@pytest.mark.parametrize('temperature,max_tokens', [(1.0, 2), (0.0, 2), (0.0, 0), (1.0, None)])
async def test_tinker_asample_allows_base_model_session_without_model_path(temperature, max_tokens):
    management = _DummyManagement()
    app = FastAPI()
    _register_tinker_sampler_routes(app, lambda: management)

    body = types.SampleRequest(
        prompt=types.ModelInput.from_ints([1, 2, 3]),
        sampling_params=types.SamplingParams(max_tokens=max_tokens, temperature=temperature),
        sampling_session_id='base-session',
        base_model='mock-model',
    )

    route = next(route for route in app.routes if getattr(route, 'path', None) == '/tinker/asample')
    request = Request({'type': 'http', 'headers': []})
    result = await route.endpoint(request, body, management)

    assert result.output_tokens == 2
    response = result.response
    assert isinstance(response, types.SampleResponse)
    assert response.sequences[0].tokens == [1, 2]
    assert response.sequences[0].logprobs == [-0.1, -0.2]
    assert management.sampler.adapter_paths == [None]
    assert management.sampler.sampling_params[0].logprobs == 1
    assert management.sampler.sampling_params[0].temperature == temperature
    assert management.sampler.sampling_params[0].max_tokens == (max_tokens if max_tokens is not None else 256)


@pytest.mark.asyncio
async def test_tinker_encoded_prompts_do_not_set_template_or_reset_prefix_cache():
    """Both calls would wait for every in-flight generation, serializing requests."""
    management = _DummyManagement()
    app = FastAPI()
    _register_tinker_sampler_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/tinker/asample')
    body = types.SampleRequest(
        prompt=types.ModelInput.from_ints([1, 2, 3]),
        sampling_params=types.SamplingParams(max_tokens=2),
        sampling_session_id='base-session',
        base_model='mock-model',
    )
    request = Request({'type': 'http', 'headers': []})

    await asyncio.gather(*(route.endpoint(request, body, management) for _ in range(3)))

    assert management.sampler.calls == []
    assert len(management.sampler.adapter_paths) == 3


@pytest.mark.asyncio
async def test_tinker_rejects_a_base_model_that_conflicts_with_the_session():
    management = _DummyManagement()
    app = FastAPI()
    _register_tinker_sampler_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/tinker/asample')
    body = types.SampleRequest(
        prompt=types.ModelInput.from_ints([1]),
        sampling_params=types.SamplingParams(max_tokens=1),
        sampling_session_id='base-session',
        base_model='different-model',
    )
    with pytest.raises(RequestRejectedError, match='base_model conflicts with the sampling session'):
        await route.endpoint(Request({'type': 'http', 'headers': []}), body, management)
    assert not management.sampler.adapter_paths

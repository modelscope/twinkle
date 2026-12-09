# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import json
import pytest
import pytest_asyncio
from fastapi import Request
from tinker import types

from tests.server.state.fake_backend import FakeBackend
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.deployment import build_deployment_app
from twinkle_server.exceptions import ResourceExhaustedError
from twinkle_server.gateway.tinker_handlers import _register_gateway_tinker_routes
from twinkle_server.sampler.concurrency import SamplerConcurrency
from twinkle_server.sampler.pool.router import SamplerRouter
from twinkle_server.sampler.tinker_handlers import _register_tinker_sampler_routes
from twinkle_server.sampler.twinkle_handlers import _register_twinkle_sampler_routes
from twinkle_server.state.server_state import ServerState
from twinkle_server.task_queue.mixin import TaskQueueMixin


@pytest.fixture(scope="session")
def _ray_runtime():
    yield


@pytest_asyncio.fixture
async def sampler_queue():
    queue = TaskQueueMixin()
    queue.state = ServerState(backend=FakeBackend())
    queue.replica_id = 'sampler-test'
    queue.deploy_adapters = {}
    queue.sampling_guard = SamplerConcurrency()
    queue._init_task_queue(TaskQueueConfig(), deployment_name='Sampler', telemetry_base_model='base')
    calls = []

    async def on_request_start(request):
        return request.state.token

    async def compute(_, inputs, *args, **kwargs):
        calls.extend(item['input_ids'] for item in inputs)
        return [SimpleNamespace(
            sequences=[], prompt_token_ids=inputs[0]['input_ids'], prompt_logprobs=None, topk_prompt_logprobs=None)]

    queue._on_request_start = on_request_start
    queue.call_backend = compute
    queue.sampler = SimpleNamespace(sample=object())
    try:
        yield queue, calls
    finally:
        await queue.shutdown_task_queue()


@pytest.mark.asyncio
async def test_tokenized_prompt_at_context_limit_is_rejected_before_admission(sampler_queue):
    queue, calls = sampler_queue
    queue.max_model_len = 8
    await queue.state.create_sampling_session({'base_model': 'base'}, sampling_session_id='context-session')

    def routes(app, _):
        _register_twinkle_sampler_routes(app, lambda: queue)
        _register_tinker_sampler_routes(app, lambda: queue)

    app = build_deployment_app('Sampler', routes)
    headers = {'x-request-id': 'context-limit', 'Authorization': 'Bearer owner'}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://sampler', headers=headers,
    ) as client:
        for endpoint in ('sample', 'sample_stream'):
            response = await client.post(f'/twinkle/{endpoint}', json={'inputs': [{'input_ids': [1] * 8}]})
            assert response.status_code == 422, response.text
            assert response.json()['category'] == 'user'
            projected = await client.post(f'/twinkle/{endpoint}', json={
                'inputs': [{'input_ids': [1] * 7, 'engine_input_ids': [1] * 8}],
            })
            assert projected.status_code == 422, projected.text
        response = await client.post('/tinker/asample', json={
            'sampling_session_id': 'context-session', 'seq_id': 0, 'num_samples': 1,
            'prompt': types.ModelInput.from_ints([1] * 8).model_dump(),
            'sampling_params': types.SamplingParams(max_tokens=1).model_dump(),
        })
        assert response.status_code == 422, response.text
        assert calls == []
        assert await queue.state.futures.count() == 0

        # A batch may contain more tokens than the context of a single prompt.
        accepted = await client.post('/twinkle/sample', json={'inputs': [{'input_ids': [1] * 7}, {'input_ids': [2] * 7}]})
        assert accepted.status_code == 200
        assert accepted.json()['status'] == 'completed'
        assert calls == [[1] * 7, [2] * 7]

        token_only = await client.post('/twinkle/sample', json={
            'inputs': [{'input_ids': [1] * 7, 'engine_input_ids': [1] * 8}], 'token_only': True,
        })
        assert token_only.json()['status'] == 'completed'
        multimodal = await client.post('/twinkle/sample', json={
            'inputs': [{'input_ids': [1] * 8, 'engine_input_ids': [1] * 8, 'images': ['fixture.png']}],
        })
        assert multimodal.json()['status'] == 'completed'


@pytest.mark.asyncio
async def test_tracked_sample_replays_before_current_context_validation(sampler_queue):
    queue, calls = sampler_queue
    queue.max_model_len = 8
    app = build_deployment_app('Sampler', lambda app, _: _register_twinkle_sampler_routes(app, lambda: queue))
    headers = {'x-request-id': 'tracked', 'Authorization': 'Bearer owner'}
    body = {'inputs': [{'input_ids': [1] * 7}], 'client_sample_id': str(uuid4())}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://sampler', headers=headers,
    ) as client:
        accepted = await client.post('/twinkle/sample', json=body)
        assert accepted.status_code == 200, accepted.text
        queue.max_model_len = 7
        replay = await client.post('/twinkle/sample', json=body)
        assert replay.json() == accepted.json()
        conflict = await client.post('/twinkle/sample', json={**body, 'inputs': [{'input_ids': [2] * 7}]})
        assert conflict.status_code == 400, conflict.text
        fresh = await client.post('/twinkle/sample', json={**body, 'client_sample_id': str(uuid4())})
        assert fresh.status_code == 422, fresh.text
        assert await queue.state.futures.count() == 1
        assert calls == [[1] * 7]

    router = SamplerRouter.__new__(SamplerRouter)
    router.state = queue.state
    router.model_id = 'base'
    dispatch = AsyncMock(side_effect=ResourceExhaustedError('Sampler pool is cold'))
    router.controller = SimpleNamespace(request=SimpleNamespace(remote=dispatch))

    def routes(app, _):
        @app.post('/sampler/{model_id}/twinkle/sample')
        async def forward(request: Request, model_id: str):
            router.model_id = model_id
            return await router.forward(request, 'twinkle/sample')

    routed_app = build_deployment_app('SamplerRouter', routes)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=routed_app),
                                 base_url='http://sampler', headers=headers) as client:
        routed = await client.post('/sampler/base/twinkle/sample', json=body)
        assert routed.status_code == 200, routed.text
        assert routed.json() == accepted.json()
        conflict = await client.post('/sampler/base/twinkle/sample', json={**body, 'inputs': [{'input_ids': [2]}]})
        assert conflict.status_code == 400, conflict.text
        wrong_model = await client.post('/sampler/other-model/twinkle/sample', json=body)
        assert wrong_model.status_code == 400, wrong_model.text
        assert 'different submission' in wrong_model.text
    dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_sample_key_conflict_checks_the_winning_receipt(sampler_queue, monkeypatch):
    queue, calls = sampler_queue
    first_reads = 0
    both_missing = asyncio.Event()
    get_submission = queue.state.futures.get_submission

    async def read_submission(*args):
        nonlocal first_reads
        record = await get_submission(*args)
        first_reads += 1
        if first_reads <= 2:
            assert record is None
            if first_reads == 2:
                both_missing.set()
            await both_missing.wait()
        return record

    # Both route handlers must pass their early check before either can enqueue.
    monkeypatch.setattr(queue.state.futures, 'get_submission', read_submission)
    app = build_deployment_app('Sampler', lambda app, _: _register_twinkle_sampler_routes(app, lambda: queue))
    headers = {'x-request-id': 'call', 'Authorization': 'Bearer owner', 'Idempotency-Key': 'same-key'}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://sampler', headers=headers,
    ) as client:
        async with asyncio.timeout(3):
            replies = await asyncio.gather(*(
                client.post('/twinkle/sample', json={'inputs': [{'input_ids': [value]}]}) for value in (1, 2)
            ))
        accepted, conflict = sorted(replies, key=lambda r: r.status_code)
        assert (accepted.status_code, conflict.status_code) == (200, 400)
        assert 'different submission' in conflict.json()['error']
        prompt, = calls
        replay = await client.post('/twinkle/sample', json={'inputs': [{'input_ids': prompt}]})
        assert replay.json()['request_id'] == accepted.json()['request_id']
        assert calls == [prompt]


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['receipt_timeout', 'receipt_already_exists', 'claim_timeout'])
async def test_redis_lost_admission_reply_recovers_exactly_one_sample(sampler_queue, monkeypatch, fault):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from twinkle_server.state.backend.base import AtomicUpdateUnconfirmedError
    from twinkle_server.state.backend.redis_backend import RedisBackend

    url = os.environ.get('TWINKLE_TEST_REDIS_URL')
    if not url:
        pytest.skip('TWINKLE_TEST_REDIS_URL is required for the Redis regression')
    queue, calls = sampler_queue
    backend = RedisBackend(url, key_prefix=f'pr427-test-{uuid4().hex}:')
    queue.state = queue._compute_worker._state = ServerState(backend=backend)
    set_nx, update_atomic = backend.set_nx, backend.update_atomic
    injected = False

    async def lose_receipt_reply(*args, **kwargs):
        nonlocal injected
        result = await set_nx(*args, **kwargs)
        if not injected:
            assert result
            injected = True
            if fault == 'receipt_timeout':
                raise RedisTimeoutError('reply lost after SET NX committed')
            return False  # redis-py's retransmit can observe its own original SET.
        return result

    async def lose_claim_reply(*args, **kwargs):
        nonlocal injected
        result = await update_atomic(*args, **kwargs)
        if not injected and isinstance(result, dict) and result.get('execution_claim'):
            injected = True
            raise AtomicUpdateUnconfirmedError('reply lost after the claim committed')
        return result

    if fault == 'claim_timeout':
        monkeypatch.setattr(backend, 'update_atomic', lose_claim_reply)
    else:
        monkeypatch.setattr(backend, 'set_nx', lose_receipt_reply)
    app = build_deployment_app('Sampler', lambda app, _: _register_twinkle_sampler_routes(app, lambda: queue))
    headers = {'x-request-id': 'lost-reply', 'Authorization': 'Bearer owner'}
    body = {'inputs': [{'input_ids': [1]}], 'client_sample_id': str(uuid4())}
    admissions = []
    monkeypatch.setattr(queue._compute_worker, 'record_admission', lambda task: admissions.append(task.request_id))
    let_engine_finish = asyncio.Event()
    both_candidates = asyncio.Event()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url='http://sampler', headers=headers,
        ) as client:
            first = await client.post('/twinkle/sample', json=body)
            if fault == 'receipt_timeout':
                assert first.status_code == 500 and not calls
                claim = queue.state.try_start_submission_future
                compute = queue.call_backend
                engine_started = asyncio.Event()
                contenders = 0

                async def claim_after_both_arrive(*args):
                    nonlocal contenders
                    contenders += 1
                    if contenders == 2:
                        both_candidates.set()
                    await both_candidates.wait()
                    return await claim(*args)

                async def held_compute(*args, **kwargs):
                    engine_started.set()
                    await let_engine_finish.wait()
                    return await compute(*args, **kwargs)

                monkeypatch.setattr(queue.state, 'try_start_submission_future', claim_after_both_arrive)
                monkeypatch.setattr(queue, 'call_backend', held_compute)
                retries = await asyncio.gather(*(client.post('/twinkle/sample', json=body) for _ in range(2)))
            else:
                retries = [first, await client.post('/twinkle/sample', json=body)]
            assert injected
            assert all(reply.status_code == 200 for reply in retries), [reply.text for reply in retries]
            request_ids = {reply.json()['request_id'] for reply in retries}
            request_id, = request_ids
            if fault == 'receipt_timeout':
                await asyncio.wait_for(engine_started.wait(), 3)
                async with asyncio.timeout(3):
                    while queue._compute_worker._detached_reserved != 1:
                        await asyncio.sleep(0.01)
                record = await queue.state.get_future(request_id)
                assert contenders == 2 and record['status'] == 'running' and record['execution_finished'] is False
                let_engine_finish.set()
            async with asyncio.timeout(3):
                while (record := await queue.state.get_future(request_id))['execution_finished'] is False:
                    await asyncio.sleep(0.01)
            assert record['status'] == 'completed' and record['replica_id'] == queue.replica_id
            assert calls == [[1]] and admissions == [request_id]
    finally:
        both_candidates.set()
        let_engine_finish.set()
        await queue.shutdown_task_queue()
        for key in await backend.keys('*'):
            await backend.delete(key)
        await backend.close()


@pytest.mark.asyncio
async def test_tinker_retries_submission_and_polling_with_the_same_sequence(sampler_queue):
    from tinker._client import AsyncTinker
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker.lib.public_interfaces.sampling_client import SamplingClient
    from tinker.lib.retry_handler import RetryConfig

    from twinkle_client import init_tinker_client

    init_tinker_client()
    queue, calls = sampler_queue
    await queue.state.create_sampling_session({'base_model': 'base'}, sampling_session_id='test-session')

    def routes(app, _):
        _register_tinker_sampler_routes(app, lambda: queue)
        _register_gateway_tinker_routes(app, lambda: queue)

    app = build_deployment_app('Sampler', routes)
    asgi = httpx.ASGITransport(app=app)
    sequences = []
    lost_poll = False

    async def send(request):
        nonlocal lost_poll
        if request.url.path == '/api/v1/asample':
            request.url = request.url.copy_with(path='/tinker/asample')
            sequences.append(json.loads(request.content)['seq_id'])
            response = await asgi.handle_async_request(request)
            if len(sequences) == 1:
                assert response.status_code == 200
                raise httpx.ReadTimeout('lost accepted reply', request=request)
            return response
        assert request.url.path == '/api/v1/retrieve_future'
        if not lost_poll:
            lost_poll = True
            return httpx.Response(410, request=request)
        request.url = request.url.copy_with(path='/retrieve_future')
        return await asgi.handle_async_request(request)

    class Holder:
        _sample_backoff_until = None
        _is_retryable_exception = staticmethod(InternalClientHolder._is_retryable_exception)
        execute_with_retries = InternalClientHolder.execute_with_retries
        run_coroutine_threadsafe = InternalClientHolder.run_coroutine_threadsafe
        get_loop = staticmethod(asyncio.get_running_loop)

        def get_telemetry(self):
            return None

        def estimate_bytes_count_in_model_input(self, prompt):
            return 4

        def sample_dispatch_rate_limit(self, _):
            return nullcontext()

        def aclient(self, _):
            return nullcontext(client)

    transport = httpx.MockTransport(send)
    async with httpx.AsyncClient(transport=transport) as http:
        client = AsyncTinker(
            base_url='http://sampler', api_key='owner', http_client=http,
            default_headers={'x-request-id': 'call', 'Authorization': 'Bearer owner'},
        )
        sampler = SamplingClient(
            Holder(), sampling_session_id='test-session', subprocess_sampling=False,
            retry_config=RetryConfig(retry_delay_base=0, jitter_factor=0),
        )
        prompt = types.ModelInput.from_ints([1])
        params = types.SamplingParams(max_tokens=1)
        async with asyncio.timeout(8):
            await sampler.sample_async(prompt, 1, params)
            await sampler.sample_async(prompt, 1, params)

    assert lost_poll
    assert sequences[:3] == [0, 0, 0]
    assert len(sequences) == 4 and sequences[3] != 0
    assert calls == [[1], [1]]

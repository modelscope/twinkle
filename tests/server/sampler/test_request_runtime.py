# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tests.server.task_queue.helpers import _DummyQueue
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.sampler.concurrency import SamplerConcurrency
from twinkle_server.task_queue.types import ExecutionScope


@pytest.mark.asyncio
async def test_encode_retains_execution_ownership_and_blocks_weight_mutation():
    import json
    from unittest.mock import AsyncMock
    from twinkle_server.sampler.runtime import SamplerRuntime

    entered, release, mutated = asyncio.Event(), asyncio.Event(), asyncio.Event()
    owner = _DummyQueue()
    owner._task_queue_config = TaskQueueConfig(inline_fast_path_timeout=0.01)
    owner.enable_compute_worker()
    owner.sampling_guard = SamplerConcurrency()
    owner._on_request_start = AsyncMock(return_value='token')

    async def encode(*args, **kwargs):
        entered.set()
        await release.wait()
        return [SimpleNamespace(data=[0.25, 0.75])]

    async def call_backend(fn, *args, **kwargs):
        return await fn(*args, **kwargs)

    owner.sampler = SimpleNamespace(encode=encode)
    owner.call_backend = call_backend
    runtime = SamplerRuntime(owner)
    mutation = None
    try:
        reply = await runtime.invoke('encode', {
            'endpoint': 'twinkle/encode', 'method': 'POST',
            'headers': [(b'content-type', b'application/json'),
                        (b'authorization', b'Bearer encode-test'), (b'x-request-id', b'encode-test')],
            'body': json.dumps({'inputs': [{'input_ids': [1, 2]}]}).encode()})
        assert reply['status'] == 200, reply['body']
        await asyncio.wait_for(entered.wait(), 1)
        scope = runtime._operations['encode'].scope
        assert scope.jobs
        assert not await runtime.operation_done('encode')

        async def update():
            mutated.set()

        mutation = asyncio.create_task(owner.sampling_guard.run(update, exclusive=True))
        await asyncio.sleep(0.02)
        assert not await runtime.operation_done('encode') and not mutated.is_set()
        release.set()
        await asyncio.wait_for(mutation, 1)
        await asyncio.wait_for(runtime._operations['encode'].task, 1)
        assert await runtime.operation_done('encode')
        result = await owner.state.get_future(json.loads(reply['body'])['request_id'])
        assert result['status'] == 'completed'
        assert result['result'] == {'data': [[0.25, 0.75]]}
        assert mutated.is_set()
    finally:
        release.set()
        if mutation is not None:
            await asyncio.gather(mutation, return_exceptions=True)
        await owner._compute_worker.stop()


@pytest.mark.asyncio
async def test_allocated_sampler_initializes_with_typed_owner_context(monkeypatch):
    from unittest.mock import Mock
    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.infra._ray.resource_manager import ResourceManager
    from twinkle_server.sampler import app as module
    from twinkle_server.state.models import RuntimeContext

    context = RuntimeContext(namespace='owned', registry_name='registry', instance_id='sampler-owned')
    allocation = object()
    manager = object()
    allocate = Mock(return_value=manager)
    sampler = SimpleNamespace()
    monkeypatch.setenv('TWINKLE_RAY_NAMESPACE', 'before')
    monkeypatch.setenv('TWINKLE_RAY_REGISTRY_NAME', 'before')
    monkeypatch.setattr(RayHelper, 'resource_manager', None)
    monkeypatch.setattr(ResourceManager, 'from_allocation', allocate)
    monkeypatch.setattr(module, 'init_twinkle_runtime', lambda **kwargs: None)
    monkeypatch.setattr(module, '_construct_sampler_backend', lambda *args: sampler)
    monkeypatch.setattr(module.SamplerManagement, '_init_task_queue', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'get_server_state', lambda: SimpleNamespace())
    monkeypatch.setattr(module.serve, 'get_replica_context', lambda: SimpleNamespace(
        replica_id=SimpleNamespace(unique_id='serve-replica')))
    owner = module.SamplerManagement.__new__(module.SamplerManagement)
    # Synchronous constructor (Ray Serve cannot await __init__): owner context, resource manager
    # and replica identity are established here; the async half runs on first check_health.
    owner.__init__(
        model_id='mock', nproc_per_node=1, device_group={'name': 'sampler', 'ranks': 1, 'device_type': 'cpu'},
        device_mesh={'dp_size': 1}, sampler_type='mock', sampling_context=context,
        placement_group=allocation, allocation_devices=['0'])
    assert owner.replica_id == context.instance_id
    assert RayHelper.resource_manager is manager
    allocate.assert_called_once_with(owner.device_group, allocation, ['0'])
    await owner.data_plane.close()


@pytest.mark.asyncio
async def test_worker_exports_actual_completion_handle_without_private_task_lookup():
    queue = _DummyQueue()
    queue._task_queue_config = TaskQueueConfig(execution_timeout=0.05)
    queue.enable_compute_worker()
    guard = SamplerConcurrency()
    entered, exit_gate = asyncio.Event(), asyncio.Event()
    scope = ExecutionScope()

    async def backend():
        entered.set()
        await exit_gate.wait()
        return 'late result'

    ref = await queue.schedule_concurrent_task(lambda: guard.run(backend), execution_scope=scope)
    try:
        await asyncio.wait_for(entered.wait(), 1)
        completion = asyncio.create_task(scope.wait())
        for _ in range(100):
            record = await queue.state.get_future(ref['request_id'])
            if record['status'] == 'failed':
                break
            await asyncio.sleep(0.01)
        assert record['status'] == 'failed'
        assert not completion.done() and guard._readers == 1
        assert len(scope.jobs) == 1
        exit_gate.set()
        await asyncio.wait_for(completion, 1)
        assert guard._readers == 0
    finally:
        exit_gate.set()
        await queue._compute_worker.stop()



@pytest.mark.asyncio
async def test_runtime_does_not_certify_an_unconfirmed_cancel_ack():
    from twinkle_server.sampler.runtime import SamplerRuntime
    from twinkle_server.exceptions import BackendBusyError
    guard = SamplerConcurrency()
    runtime = SamplerRuntime(SimpleNamespace(sampling_guard=guard))
    task = asyncio.create_task(asyncio.sleep(0))
    await task
    from twinkle_server.sampler.runtime import SamplingOperation
    runtime._operations['cancelled'] = SamplingOperation(ExecutionScope(), task)
    guard.invalidate_weights(RuntimeError('cancel ACK preceded actual generation exit'))
    with pytest.raises(BackendBusyError):
        await runtime.operation_done('cancelled')
    assert 'cancelled' in runtime._operations


@pytest.mark.asyncio
async def test_cold_lora_config_does_not_block_sampler_health(monkeypatch):
    import json
    import sys
    from twinkle_server.sampler.runtime import SamplerRuntime
    entered, release = threading.Event(), threading.Event()
    calls = []

    class ColdConfig:

        def __init__(self, **kwargs):
            entered.set()
            assert release.wait(2)

    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(LoraConfig=ColdConfig))

    async def call_backend(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def add_adapter(name, config):
        calls.append((name, config))

    owner = SimpleNamespace(
        model_id='mock',
        sampling_guard=SamplerConcurrency(),
        sampler=SimpleNamespace(add_adapter_to_sampler=add_adapter),
        call_backend=call_backend)
    runtime = SamplerRuntime(owner)
    payload = {
        'endpoint': 'twinkle/add_adapter_to_sampler',
        'method': 'POST',
        'headers': [(b'content-type', b'application/json'), (b'x-request-id', b'configuration')],
        'body': json.dumps({
            'adapter_name': 'a',
            'config': {
                'r': 4
            }
        }).encode()
    }
    invocation = asyncio.create_task(runtime.invoke('configuration', payload))
    try:
        began = await asyncio.to_thread(entered.wait, 5)
        assert began, invocation.result() if invocation.done() else 'Configuration route did not start'
        assert (await asyncio.wait_for(runtime.runtime_identity(), 0.1))['unhealthy'] is False
        assert not invocation.done() and not calls
        release.set()
        assert (await invocation)['status'] == 200
        await runtime._operations['configuration'].task
        assert await runtime.operation_done('configuration')
        assert len(calls) == 1
    finally:
        release.set()
        await asyncio.gather(invocation, return_exceptions=True)


@pytest.mark.asyncio
async def test_managed_compute_http_cannot_bypass_pool_admission(monkeypatch):
    import httpx
    from fastapi import FastAPI
    from twinkle_server.exceptions import RequestRejectedError
    from twinkle_server.sampler import app as module

    def scaffold(title, register_routes, **kwargs):
        app = FastAPI()
        register_routes(app, lambda: SimpleNamespace())
        return app

    monkeypatch.setattr(module, 'build_deployment_app', scaffold)
    monkeypatch.setattr(module, 'bind_deployment', lambda app, *args, **kwargs: app)
    args = {
        'model_id': 'mock',
        'nproc_per_node': 1,
        'device_group': {
            'name': 'sampler',
            'ranks': 1,
            'device_type': 'cpu'
        },
        'device_mesh': {
            'dp_size': 1
        },
        'deploy_options': {},
        'sampler_type': 'mock'
    }
    managed = module.build_sampler_app(**args, sampling_context={'instance_id': 'owned'})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=managed), base_url='http://test') as client:
        with pytest.raises(RequestRejectedError, match='stable sampler endpoint'):
            await client.post('/twinkle/create', json={})
    standalone = module.build_sampler_app(**args)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=standalone), base_url='http://test') as client:
        assert (await client.post('/twinkle/create', json={})).status_code == 200


@pytest.mark.asyncio
async def test_scope_waits_for_jobs_registered_by_an_earlier_job():
    scope = ExecutionScope()
    child_started, child_release, parent_release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def child():
        child_started.set()
        await child_release.wait()

    async def parent():
        await parent_release.wait()
        scope.track(asyncio.create_task(child()))

    scope.track(asyncio.create_task(parent()))
    waiter = asyncio.create_task(scope.wait())
    try:
        await asyncio.sleep(0)
        parent_release.set()
        await child_started.wait()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(waiter), 0.05)
        child_release.set()
        await waiter
    finally:
        child_release.set()
        await asyncio.gather(waiter, return_exceptions=True)


def test_shared_sampler_template_requests_do_not_reach_a_worker(monkeypatch):
    from fastapi.testclient import TestClient

    from twinkle_server.config.application_spec import SamplerArgs
    from twinkle_server.sampler.pool import router

    monkeypatch.setattr(router, 'bind_deployment', lambda app, *args, **kwargs: app)
    model_id = 'Qwen/Qwen4-35B-A3B'
    args = SamplerArgs(model_id=f'/models/{model_id}', device_group={'ranks': 1}, device_mesh={'dp_size': 1},
                       sampler_type='vllm', engine_args={'trust_remote_code': True})
    client = TestClient(router.build_sampler_router('test', 'sampler', {}, model_id=model_id, args=args))
    endpoint = '/twinkle/set_template'
    headers = {'authorization': 'Bearer test', 'x-request-id': 'sampler-template-test'}

    native = {'template_cls': 'Template', 'init_kwargs': {'model_id': model_id}}
    swift = {'template_cls': 'SwiftTemplate',
             'init_kwargs': {'template_spec': {'model': {'model_id_or_dir': model_id}, 'model_info': {}}}}
    assert client.post(endpoint, json=native, headers=headers).json() == {'status': 'ok'}
    assert client.post(endpoint, json=swift, headers=headers).json() == {'status': 'ok'}
    assert client.post(endpoint, json={**native, 'init_kwargs': {'model_id': 'another-model'}},
                       headers=headers).status_code == 400
    assert client.post(endpoint, json={**swift, 'init_kwargs': {'template_spec': {
        'model': {'model_id_or_dir': 'another-model'}, 'model_info': {}
    }}}, headers=headers).status_code == 400


@pytest.mark.parametrize('config_path', [
    'cookbook/client/server/transformer/server_config.yaml',
    'cookbook/client/async_rl/server_config.yaml',
], ids=['transformer', 'async_rl'])
def test_grpo_cookbook_accepts_its_sampler_template_request(monkeypatch, tmp_path, config_path):
    from fastapi.testclient import TestClient

    from twinkle_server.config import ServerConfig
    from twinkle_server.sampler.pool import router

    monkeypatch.setenv('TWINKLE_LOCAL_MODEL_PATH', str(tmp_path / 'Qwen3.5-4B'))
    config = ServerConfig.from_yaml(config_path)
    sampler = next(app for app in config.applications if app.name == 'sampler-Qwen3.5-4B')
    monkeypatch.setattr(router, 'bind_deployment', lambda app, *args, **kwargs: app)
    app = router.build_sampler_router('test', 'sampler', {}, model_id='Qwen/Qwen3.5-4B', args=sampler.args)

    with TestClient(app) as client:
        response = client.post(
            '/twinkle/set_template',
            headers={'x-request-id': 'grpo-sampler-template'},
            json={'template_cls': 'Qwen3_5Template', 'init_kwargs': {'enable_thinking': False}},
        )

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}

# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.checkpoint import checkpoint_manager as storage
from twinkle_server.config.application_spec import SamplerArgs
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.lifecycle.submit import resolve_twinkle_adapter_name
from twinkle_server.middleware.auth import verify_request_token
from twinkle_server.sampler.pool.controller import SamplerController
from twinkle_server.sampler.submission import SampleSubmission


@pytest.fixture(scope='session', autouse=True)
def _ray_runtime():
    yield


class Driver:

    def __init__(self):
        self.started = []
        self.stopped = []
        self.calls = []
        self.finish = asyncio.Event()
        self.start_gate = asyncio.Event()
        self.start_gate.set()
        self.fail_start = False
        self.fail_close = False

    async def start(self, instance):
        self.started.append(instance.identity)
        await self.start_gate.wait()
        if self.fail_start:
            raise RuntimeError('allocation failed')
        instance.devices = [str(len(self.started))]

    async def invoke(self, instance, ticket, payload, queue=None):
        self.calls.append((instance.identity, payload))
        return {'status': 200, 'headers': [], 'body': b'{"status":"pending"}'}

    async def wait_operation(self, instance, ticket):
        await self.finish.wait()

    async def load_weights(self, instance, path):
        self.calls.append((instance.identity, {'base_path': path}))

    async def shutdown(self, instance):
        if self.fail_close:
            raise RuntimeError('death unconfirmed')
        self.stopped.append(instance.identity)

    async def recover_orphans(self):
        pass


def setup(minimum=2, maximum=4, target=1):
    args = SamplerArgs(
        model_id='mock',
        sampler_type='mock',
        device_group={
            'name': 'sampler',
            'ranks': 1,
            'device_type': 'cpu'
        },
        device_mesh={'dp_size': 1},
        min_replicas=minimum,
        max_replicas=maximum,
        target_ongoing_requests=target,
        idle_timeout_s=10)
    driver = Driver()
    clock = SimpleNamespace(now=0)
    pool = SamplerController(
        args, driver, {
            'startup_timeout_s': 2,
            'shutdown_timeout_s': 1,
            'sweep_interval_s': 1
        }, clock=lambda: clock.now)
    return pool, driver, clock


def request(endpoint='twinkle/sample', body=None):
    return {
        'endpoint': endpoint,
        'body': json.dumps(body or {}).encode(),
        'method': 'POST',
        'headers': [(b'x-request-id', b'test')],
        'query_string': b''
    }


async def settle_starts(pool):
    await asyncio.gather(*tuple(pool.lifecycle.startups.values()), return_exceptions=True)


async def settle_jobs(pool):
    await asyncio.gather(*tuple(pool.lifecycle.jobs), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(('full_checkpoint', 'patched'), [
    (False, False), (True, False), (True, True),
])
async def test_sampler_holds_selected_version_through_generation_after_reply(
    tmp_path, monkeypatch, full_checkpoint, patched,
):
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('owner')
    manager.training_run_manager._write_info('run', {'base_model': 'mock'})
    filename = 'model.safetensors' if full_checkpoint else 'adapter_config.json'

    async def save(value, name, output_dir):
        directory = Path(output_dir, name)
        directory.mkdir()
        (directory / filename).write_text(value)
        return str(directory)

    uri, public = await manager.save_sampler('run', 'step', partial(save, 'old'))
    old = Path(public).resolve()
    replay = old
    pool, driver, clock = setup(minimum=0 if full_checkpoint else 1, maximum=1)
    blocked = asyncio.Event()
    acquire = storage.acquire_lock

    def observe_lock(lock, blocking):
        acquired = acquire(lock, blocking)
        if not acquired:
            blocked.set()
        return acquired

    monkeypatch.setattr(storage, 'acquire_lock', observe_lock)
    wait_operation = driver.wait_operation
    load_weights = driver.load_weights
    loaded = []

    async def finish_operation(*args):
        reading_old = not driver.finish.is_set()
        await wait_operation(*args)
        if reading_old:
            assert (old / filename).read_text() == 'old'

    async def load(instance, path):
        if path is not None:
            loaded.append(Path(path, filename).read_text())
        await load_weights(instance, path)

    driver.wait_operation = finish_operation
    driver.load_weights = load
    overwrite = None
    try:
        reply = await asyncio.wait_for(pool.request(request(), checkpoint=('owner', uri), allow_full_checkpoint=True), 4)
        assert json.loads(reply['body'])['status'] == 'pending'
        assert driver.calls[-1][1]['checkpoint_path'] == str(old)
        if full_checkpoint:
            replay = Path(pool._actions[-1]['base_path'])
        if not full_checkpoint:
            peer = await asyncio.wait_for(pool.request(request(), checkpoint=('owner', uri), allow_full_checkpoint=True), 4)
            assert json.loads(peer['body'])['status'] == 'pending'
            assert driver.calls[-1][1]['checkpoint_path'] == str(old)
        overwrite = asyncio.create_task(manager.save_sampler('run', 'step', partial(save, 'new')))
        await asyncio.wait_for(blocked.wait(), 4)
        assert not overwrite.done()
        assert (old / filename).read_text() == 'old'
        driver.finish.set()
        await asyncio.wait_for(overwrite, 4)
        assert Path(public, filename).read_text() == 'new'
        if full_checkpoint:
            assert (replay / filename).read_text() == 'old'
            await settle_jobs(pool)
            if patched:
                assert (await pool.request(request('twinkle/apply_patch')))['status'] == 200
                await settle_jobs(pool)
            clock.now = 30
            await pool.sweep()
            assert not pool._ready_instances()
            reply = await asyncio.wait_for(pool.request(request(), checkpoint=('owner', uri), allow_full_checkpoint=True), 4)
            assert reply['status'] == 200
            new = Path(public).resolve(strict=True)
            assert driver.calls[-1][1]['checkpoint_path'] == str(new)
            assert loaded == ['old', 'old', 'new']
        assert replay.exists() is patched
    finally:
        driver.finish.set()
        if overwrite is not None:
            await asyncio.gather(overwrite, return_exceptions=True)
        await pool.shutdown()
    assert not replay.exists()


@pytest.mark.asyncio
async def test_cold_sample_retry_joins_disconnected_submission(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from twinkle_server.telemetry import tracing

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing.trace, 'get_tracer', provider.get_tracer)

    def forwarded_request():
        payload = request()
        carrier = {}
        tracing.inject_context(carrier)
        payload['headers'].extend((key.encode(), value.encode()) for key, value in carrier.items())
        return payload

    pool, driver, _ = setup(minimum=0, maximum=1)
    driver.start_gate.clear()
    submission = SampleSubmission('req_same', 'original')
    try:
        with tracing.traced_operation('sampler.forward') as forwarding:
            original = asyncio.create_task(pool.request(forwarded_request(), submission=submission))
            while not driver.started:
                await asyncio.sleep(0)
            original.cancel()
            with pytest.raises(asyncio.CancelledError):
                await original
        with pytest.raises(RequestRejectedError, match='different submission'):
            await pool.request(request(), submission=SampleSubmission('req_same', 'changed'))
        with tracing.traced_operation('sampler.forward.retry'):
            retry = asyncio.create_task(pool.request(forwarded_request(), submission=submission))
            await asyncio.sleep(0)
            driver.start_gate.set()
            assert (await retry)['status'] == 200
        assert len(driver.calls) == len(driver.started) == 1
        wait, = [span for span in exporter.get_finished_spans() if span.name == 'sampler.wait_for_replica']
        assert wait.parent.trace_id == forwarding.get_span_context().trace_id
        assert wait.parent.span_id == forwarding.get_span_context().span_id
        assert wait.parent.is_remote
        original_span, = [span for span in exporter.get_finished_spans() if span.name == 'sampler.forward']
        assert wait.start_time < original_span.end_time < wait.end_time
    finally:
        driver.start_gate.set()
        driver.finish.set()
        await pool.shutdown()
        provider.shutdown()


@pytest.mark.asyncio
async def test_tinker_capacity_failure_replays_after_disconnect(monkeypatch):
    from tests.server.state.fake_backend import FakeBackend
    from twinkle_server.resources.allocation import CapacityUnavailableError
    from twinkle_server.state.future_manager import FutureManager

    pool, driver, _ = setup(minimum=0, maximum=1)
    driver.base_model = 'public-model'
    futures = FutureManager(FakeBackend(), 300)
    monkeypatch.setattr('twinkle_server.sampler.pool.controller.get_server_state',
                        lambda: SimpleNamespace(futures=futures))
    entered, resume = asyncio.Event(), asyncio.Event()
    attempts = []

    async def unavailable(instance):
        attempts.append(instance.identity)
        entered.set()
        await resume.wait()
        raise CapacityUnavailableError('No single-node allocation available for 2 GPU devices')

    monkeypatch.setattr(driver, 'start', unavailable)
    payload = request('tinker/asample')
    submission = SampleSubmission('req_capacity', 'fingerprint')

    async def submit():
        return await pool.request(payload, submission=submission, owner_token='alice')

    original = asyncio.create_task(submit())
    try:
        await entered.wait()
        original.cancel()
        with pytest.raises(asyncio.CancelledError):
            await original
        retry = asyncio.create_task(submit())
        resume.set()
        response = await retry
        assert response['status'] == 200
        assert json.loads(response['body'])['request_id'] == submission.request_id
        assert await submit() == response
        record = await futures.get_submission(submission.request_id, submission.fingerprint, 'alice')
        assert record.status == 'failed' and record.failure.reason_code == 'capacity_unavailable'
        assert 'public-model' in record.failure.message
        assert len(attempts) == 1 and driver.calls == []

        untracked = await pool.request(payload)
        assert untracked['status'] == 409
        assert '2 GPU' in json.loads(untracked['body'])['error']
    finally:
        resume.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_busy_sampler_serves_requests_when_expansion_fails(monkeypatch):
    from twinkle_server.resources.allocation import CapacityUnavailableError

    pool, driver, _ = setup(minimum=1, maximum=2)
    try:
        await pool.request(request())

        async def unavailable(instance):
            raise CapacityUnavailableError('No capacity for another sampler')

        monkeypatch.setattr(driver, 'start', unavailable)
        assert (await pool.request(request('tinker/asample')))['status'] == 200
        await settle_starts(pool)
        assert len(driver.calls) == 2
        assert driver.calls[0][0] == driver.calls[1][0]
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_serve_disconnect_preserves_sampler_rpc_on_retry(unused_tcp_port):
    import httpx
    import ray
    from fastapi import FastAPI
    from ray import serve

    @serve.deployment
    class Replica:
        def __init__(self):
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self.events = []

        async def invoke(self):
            self.events.append('started')
            self.entered.set()
            try:
                await self.release.wait()
                self.events.append('completed')
                return {'status': 200, 'headers': [], 'body': b'ok'}
            except asyncio.CancelledError:
                self.events.append('cancelled')
                raise

        async def wait_started(self):
            await self.entered.wait()

        async def finish(self):
            self.release.set()

        async def outcome(self):
            return self.events

    class ServeDriver(Driver):
        async def invoke(self, instance, ticket, payload, queue=None):
            return await serve.get_app_handle('disconnect-replica').invoke.remote()

        async def wait_operation(self, instance, ticket):
            pass

    @ray.remote
    class Pool:
        def __init__(self):
            pool, _, _ = setup(minimum=1, maximum=1)
            pool.driver = ServeDriver()
            self.pool = pool
            self.count = 0
            self.disconnected = asyncio.Event()
            self.retry_joined = asyncio.Event()

        async def forward(self):
            self.count += 1
            if self.count == 2:
                self.retry_joined.set()
            try:
                return await self.pool.request(request(), submission=SampleSubmission('req_same', 'same-body'))
            except asyncio.CancelledError:
                self.disconnected.set()
                raise

        async def wait_disconnect(self):
            await self.disconnected.wait()

        async def wait_retry(self):
            await self.retry_joined.wait()

        async def outcome(self):
            return len(self.pool.driver.started), self.pool.driver.stopped

    app = FastAPI()

    @serve.deployment
    @serve.ingress(app)
    class Router:
        def __init__(self, pool):
            self.pool = pool

        @app.get('/')
        async def forward(self):
            return (await self.pool.forward.remote())['body'].decode()

    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(num_cpus=4, include_dashboard=False)
    try:
        serve.start(http_options={'host': '127.0.0.1', 'port': unused_tcp_port})
        replica = serve.run(Replica.bind(), name='disconnect-replica', route_prefix=None)
        pool = Pool.remote()
        serve.run(Router.bind(pool), name='disconnect-router', route_prefix='/')
        async with httpx.AsyncClient(timeout=15) as http:
            url = f'http://127.0.0.1:{unused_tcp_port}/'
            original = asyncio.create_task(http.get(url))
            await asyncio.wait_for(replica.wait_started.remote(), 10)
            original.cancel()
            with pytest.raises(asyncio.CancelledError):
                await original
            await asyncio.wait_for(pool.wait_disconnect.remote(), 10)
            retry = asyncio.create_task(http.get(url))
            await asyncio.wait_for(pool.wait_retry.remote(), 10)
            await replica.finish.remote()
            assert (await retry).json() == 'ok'
            assert await replica.outcome.remote() == ['started', 'completed']
            assert await pool.outcome.remote() == (1, [])
    finally:
        serve.shutdown()
        if owns_ray:
            ray.shutdown()


@pytest.mark.asyncio
async def test_shutdown_rejects_unconfirmed_release_and_allows_retry():
    pool, driver, _ = setup()
    await pool.initialize()
    driver.fail_close = True
    try:
        with pytest.raises(RuntimeError, match='shutdown.*unconfirmed'):
            await pool.shutdown()
        assert pool._owned_count() == 2 and not driver.stopped
        assert all(instance.state == 'QUARANTINED' for instance in pool.instances.values())
    finally:
        driver.fail_close = False
        await pool.shutdown()
    assert pool._owned_count() == 0 and len(driver.stopped) == 2


@pytest.mark.asyncio
async def test_minimum_expand_and_reclaim_only_idle_extras():
    pool, driver, clock = setup()
    await pool.initialize()
    assert len(driver.started) == 2
    try:
        for _ in range(8):
            await pool.request(request())
            await settle_starts(pool)
        assert len(driver.started) == 4 and pool._owned_count() == 4
        live = pool._ready_instances()
        assert all(instance.requests for instance in live)
        assert max(len(instance.requests) for instance in live) - min(len(instance.requests) for instance in live) <= 1
        clock.now = 30
        await pool.sweep()
        assert not driver.stopped
        driver.finish.set()
        await settle_jobs(pool)
        clock.now += 11
        await pool.sweep()
        await settle_jobs(pool)
        assert len(driver.stopped) == 2 and len(pool._ready_instances()) == 2
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_waiter_cancellation_preserves_generation_and_defers_control():
    pool, driver, _ = setup()
    await pool.initialize()
    await pool.request(request())
    control = asyncio.create_task(pool.request(request('twinkle/set_template', {'template_cls': 'Template'})))
    try:
        await asyncio.sleep(0)
        control.cancel()
        await asyncio.gather(control, return_exceptions=True)
        assert pool._guard._readers == 1
        assert sum(len(instance.requests) for instance in pool.instances.values()) == 1
        assert len(driver.calls) == 1
        driver.finish.set()
        await settle_jobs(pool)
        assert any(payload['endpoint'] == 'twinkle/set_template' for _, payload in driver.calls)
        assert pool._actions[0]['endpoint'] == 'twinkle/set_template'
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_new_instance_replays_controls_not_lora_weight_cache():
    pool, driver, _ = setup(minimum=1, target=1)
    driver.finish.set()
    await pool.initialize()
    try:
        await pool.request(request('twinkle/set_template', {'template_cls': 'Template'}))
        driver.finish.clear()
        await pool.request(request(body={'adapter_uri': 'checkpoint-A'}))
        await pool.request(request(body={'adapter_uri': 'checkpoint-B'}))
        driver.finish.set()
        await settle_starts(pool)
        await settle_jobs(pool)
        assert len(driver.started) == 2
        new = driver.started[-1]
        replay = [payload for identity, payload in driver.calls if identity == new]
        assert replay and all(payload['endpoint'] == 'twinkle/set_template' for payload in replay)
        assert all('adapter_uri' not in json.loads(payload['body']) for payload in pool._actions)
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_quarantine_counts_against_maximum_until_confirmed_death():
    pool, driver, _ = setup(minimum=1, maximum=1)
    await pool.initialize()
    instance = pool._ready_instances()[0]
    driver.fail_close = True
    await pool._close(instance)
    try:
        assert instance.state == 'QUARANTINED'
        for _ in range(3):
            await pool.sweep()
            await settle_jobs(pool)
        assert len(driver.started) == 1 and pool._owned_count() == 1
        driver.fail_close = False
        await pool.sweep()
        await settle_jobs(pool)
        await pool.sweep()
        await settle_starts(pool)
        assert len(driver.started) == 2 and len(pool._ready_instances()) == 1
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_startup_failure_rolls_back_loaded_minimum():
    pool, driver, _ = setup()
    original = driver.start

    async def fail_second(instance):
        if len(driver.started) == 1:
            driver.fail_start = True
        await original(instance)

    driver.start = fail_second
    with pytest.raises(RuntimeError, match='allocation'):
        await pool.initialize()
    assert not pool._ready and pool._owned_count() == 0


@pytest.mark.asyncio
async def test_lazy_first_requests_share_one_startup():
    pool, driver, _ = setup(minimum=0, maximum=1)
    await pool.initialize()
    driver.start_gate.clear()
    calls = [asyncio.create_task(pool.request(request())) for _ in range(8)]
    try:
        for _ in range(10):
            await asyncio.sleep(0)
        assert len(driver.started) == 1
        driver.start_gate.set()
        await asyncio.wait_for(asyncio.gather(*calls), 2)
        assert len(driver.started) == 1
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['raise', 'http_error'])
async def test_partial_control_broadcast_fences_all_participants(fault):
    pool, driver, _ = setup()
    driver.finish.set()
    await pool.initialize()
    invoke = driver.invoke
    changed = []

    async def update(instance, ticket, payload, queue=None):
        changed.append(instance.identity)
        if len(changed) == 2:
            if fault == 'raise':
                raise ConnectionError('update ACK unknown')
            return {'status': 500, 'headers': [], 'body': b'error'}
        return await invoke(instance, ticket, payload, queue)

    driver.invoke = update
    try:
        if fault == 'raise':
            with pytest.raises(ConnectionError):
                await pool.request(request('twinkle/set_template'))
        else:
            reply = await pool.request(request('twinkle/set_template'))
            assert reply['status'] == 500
        await settle_jobs(pool)
        assert len(driver.stopped) == 2
        assert not pool._ready_instances() and not pool._actions
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault_at,expect_fence', [(1, False), (2, True)])
async def test_user_error_rejection_fences_only_after_partial_apply(fault_at, expect_fence):
    """A 4xx rejection (RequestRejectedError) before any replica applied keeps healthy
    replicas serving; a rejection after partial apply must fence the diverged pool."""
    pool, driver, _ = setup()
    driver.finish.set()
    await pool.initialize()
    invoke = driver.invoke
    changed = []

    async def update(instance, ticket, payload, queue=None):
        changed.append(instance.identity)
        if len(changed) == fault_at:
            return {'status': 400, 'headers': [], 'body': b'{"error":"rejected"}'}
        return await invoke(instance, ticket, payload, queue)

    driver.invoke = update
    try:
        reply = await pool.request(request('twinkle/set_template'))
        assert reply['status'] == 400
        await settle_jobs(pool)
        if expect_fence:
            assert len(driver.stopped) == 2
            assert not pool._ready_instances() and not pool._actions
        else:
            assert not driver.stopped
            assert len(pool._ready_instances()) == 2
            assert not pool._actions  # a rejection commits nothing
            # The healthy pool must keep serving immediately after the rejection.
            driver.invoke = invoke
            reply = await pool.request(request())
            assert reply['status'] == 200
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_unknown_generation_exit_keeps_quarantined_capacity_reserved():
    pool, driver, clock = setup(minimum=1, maximum=1)
    await pool.initialize()
    driver.fail_close = True

    async def unknown(*args):
        raise TimeoutError('generation completion unknown')

    driver.wait_operation = unknown
    await pool.request(request())
    await settle_jobs(pool)
    instance = next(iter(pool.instances.values()))
    assert instance.state == 'QUARANTINED' and instance.requests
    clock.now = 100
    await pool.sweep()
    await settle_jobs(pool)
    assert len(driver.started) == 1 and instance.requests
    driver.fail_close = False
    await pool.sweep()
    await settle_jobs(pool)
    assert instance.state == 'STOPPED' and not instance.requests
    await pool.shutdown()


@pytest.mark.asyncio
async def test_replaying_config_has_the_same_startup_deadline():
    pool, driver, _ = setup(minimum=0, maximum=1)
    await pool.initialize()
    pool._actions.append(request('twinkle/set_template'))
    pool.budgets = pool.budgets.model_copy(update={'startup_timeout_s': 0.05})
    instance = pool._new_instance()
    with pytest.raises(TimeoutError):
        await pool.lifecycle.startups[instance.identity]
    assert instance.state == 'STOPPED' and driver.stopped == [instance.identity]
    await pool.shutdown()


def full_checkpoint_path(root, name):
    directory = root / name
    directory.mkdir()
    (directory / 'model.safetensors').touch()
    return str(directory)



@pytest.mark.asyncio
async def test_public_full_checkpoint_does_not_mutate_pool(tmp_path):
    pool, driver, _ = setup(minimum=1, maximum=1)
    driver.finish.set()
    try:
        with pytest.raises(RequestRejectedError, match='sampler management'):
            await pool.request(request(), checkpoint=('owner', full_checkpoint_path(tmp_path, 'checkpoint')))
        assert pool._base_path is None
        assert not pool._actions
        assert not [payload for _, payload in driver.calls if 'base_path' in payload]
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['control', 'weights'])
async def test_mutation_reserves_every_replica_against_idle_sweep(kind, tmp_path):
    pool, driver, clock = setup(minimum=1, maximum=2)
    driver.finish.set()
    await pool.initialize()
    pool._new_instance()
    await settle_starts(pool)
    clock.now = 20
    entered, resume = asyncio.Event(), asyncio.Event()
    invoke, load = driver.invoke, driver.load_weights

    async def update(instance, *args):
        entered.set()
        await resume.wait()
        assert instance.state == 'READY'
        return await (invoke(instance, *args) if kind == 'control' else load(instance, *args))

    if kind == 'control':
        driver.invoke = update
        task = asyncio.create_task(pool.request(request('twinkle/set_template')))
    else:
        driver.load_weights = update
        task = asyncio.create_task(pool.request(request(), checkpoint=('owner', full_checkpoint_path(tmp_path, 'B')), allow_full_checkpoint=True))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await pool.sweep()
        # Only wait for the close jobs, never for the deliberately blocked mutation.
        await asyncio.gather(*tuple(pool.lifecycle.closing.values()))
        assert len(pool._ready_instances()) == 2
        assert not driver.stopped
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['invoke', 'wait_operation', 'load_weights'])
async def test_control_deadline_fences_all_participants(stage, tmp_path):
    pool, driver, _ = setup()
    driver.finish.set()
    pool.args.queue_config.execution_timeout = 0.03
    entered, resume = asyncio.Event(), asyncio.Event()

    async def blocked(*args):
        entered.set()
        await resume.wait()

    setattr(driver, stage, blocked)
    task = asyncio.create_task(pool.request(
        request() if stage == 'load_weights' else request('twinkle/set_template'),
        checkpoint=('owner', full_checkpoint_path(tmp_path, 'B')) if stage == 'load_weights' else None,
        allow_full_checkpoint=True))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), 0.3)
        assert task.done(), 'Configured execution deadline was not enforced'
        await settle_jobs(pool)
        assert not pool._ready_instances()
        assert len(driver.stopped) == 2
        assert not pool._actions
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('endpoint', ['twinkle/sample', 'twinkle/sample_stream', 'twinkle/encode', 'tinker/asample'])
async def test_original_weights_restored_before_ordinary_request(endpoint, tmp_path):
    pool, driver, _ = setup(minimum=1, maximum=1)
    ordinary = None
    try:
        checkpoint = full_checkpoint_path(tmp_path, 'checkpoint')
        await pool.request(request(), checkpoint=('owner', checkpoint), allow_full_checkpoint=True)
        ordinary = asyncio.create_task(pool.request(request(endpoint)))
        await asyncio.sleep(0)
        assert not ordinary.done()
        assert [payload['base_path'] for _, payload in driver.calls if 'base_path' in payload] == [checkpoint]

        driver.finish.set()
        assert (await ordinary)['status'] == 200
        await settle_jobs(pool)
        assert driver.calls[-2][1] == {'base_path': None}
        assert driver.calls[-1][1]['endpoint'] == endpoint
        assert not pool._actions
    finally:
        driver.finish.set()
        if ordinary is not None:
            await asyncio.gather(ordinary, return_exceptions=True)
        await pool.shutdown()


@pytest.mark.asyncio
async def test_superseded_checkpoint_is_not_needed_to_start_new_replica(tmp_path):
    pool, driver, _ = setup(minimum=1)
    driver.finish.set()
    first, second = (full_checkpoint_path(tmp_path, name) for name in ('A', 'B'))
    valid = {first, second}
    original = driver.load_weights

    async def load(instance, path):
        if path not in valid:
            raise FileNotFoundError(path)
        await original(instance, path)

    driver.load_weights = load
    try:
        for path in (first, second):
            await pool.request(request(), checkpoint=('owner', path), allow_full_checkpoint=True)
            await settle_jobs(pool)
        valid.remove(first)
        instance = pool._new_instance()
        await pool.lifecycle.startups[instance.identity]
        assert instance.state == 'READY'
        assert [payload['base_path'] for identity, payload in driver.calls
                if identity == instance.identity and 'base_path' in payload] == [second]
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_queued_control_expires_without_mutating_or_fencing_generation():
    pool, driver, _ = setup(minimum=1, maximum=1)
    pool.args.queue_config.queue_timeout = 0.02
    await pool.request(request())
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(pool.request(request('twinkle/set_template')), 1)
        assert len(driver.calls) == 1 and not driver.stopped
        driver.finish.set()
        await settle_jobs(pool)
        await pool.request(request('twinkle/set_template'))
        assert len(driver.calls) == 2
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_cancelled_control_waiter_keeps_replica_occupied_until_completion():
    pool, driver, clock = setup(minimum=1, maximum=2)
    await pool.initialize()
    pool._new_instance()
    await settle_starts(pool)
    entered = asyncio.Event()
    invoke = driver.invoke

    async def update(*args):
        entered.set()
        return await invoke(*args)

    driver.invoke = update
    task = asyncio.create_task(pool.request(request('twinkle/set_template')))
    try:
        await entered.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        clock.now = 30
        await pool.sweep()
        assert len(pool._ready_instances()) == 2 and not driver.stopped
        driver.finish.set()
        await settle_jobs(pool)
        clock.now += 11
        await pool.sweep()
        await settle_jobs(pool)
        assert len(pool._ready_instances()) == 1
    finally:
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_control_timeout_retains_unknown_allocations_then_recovers():
    pool, driver, _ = setup(minimum=2, maximum=2)
    pool.args.queue_config.execution_timeout = 0.02
    driver.fail_close = True
    try:
        with pytest.raises(TimeoutError):
            await pool.request(request('twinkle/set_template'))
        await settle_jobs(pool)
        assert all(i.state == 'QUARANTINED' and i.requests for i in pool.instances.values())
        await pool.sweep()
        await settle_jobs(pool)
        assert len(driver.started) == 2
        driver.fail_close = False
        driver.finish.set()
        await pool.sweep()
        await settle_jobs(pool)
        await pool.sweep()
        await settle_starts(pool)
        await pool.request(request())
        assert len(driver.started) == 4
        assert len(pool._ready_instances()) == 2
    finally:
        driver.fail_close = False
        driver.finish.set()
        await pool.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(('identity_headers', 'request_ids', 'scope'), [
    ([], [b'legacy-id', b'legacy-id'], 'legacy-id'),
    ([(b'x-twinkle-client-id', b'client-id')], [b'req-a', b'req-b'], 'client-id'),
    ([(b'x-twinkle-client-id', b'client-id'), (b'x-twinkle-session-id', b'session-id')],
     [b'req-a', b'req-b'], 'session-id'),
])
async def test_adapter_name_and_replay_use_the_same_stable_scope(identity_headers, request_ids, scope):
    endpoint = 'twinkle/add_adapter_to_sampler'
    token = b'Bearer token'
    for request_id in request_ids:
        headers = [(b'x-request-id', request_id), (b'authorization', token), *identity_headers]
        incoming = Request({'type': 'http', 'path': f'/{endpoint}', 'headers': headers})

        async def resolve(req):
            assert req.state.request_id == request_id.decode()
            return resolve_twinkle_adapter_name(req, 'adapter')

        assert await verify_request_token(incoming, resolve) == f'{scope}-adapter'
        action = {'endpoint': endpoint, 'headers': headers, 'body': b'{"adapter_name":"adapter"}'}
        assert SamplerController._action_key(action) == (endpoint, token, scope.encode(), 'adapter')


@pytest.mark.asyncio
async def test_replay_compacts_setters_per_owner_without_crossing_patch():
    pool, driver, _ = setup(minimum=1)
    driver.finish.set()
    try:
        for index in range(12):
            await pool.request(request('twinkle/set_template', {'template_cls': f'T{index}'}))
        sessions = [('one', 'session-a', (2, 4)), ('one', 'session-b', (4, 8)), ('two', None, (8, 16))]
        for owner, session, ranks in sessions:
            for rank in ranks:
                payload = request('twinkle/add_adapter_to_sampler', {'adapter_name': 'same', 'config': {'r': rank}})
                if session:
                    payload['headers'] = [(b'x-request-id', f'request-{rank}'.encode()),
                                          (b'x-twinkle-session-id', session.encode())]
                payload['headers'].append((b'twinkle-authorization', owner.encode()))
                await pool.request(payload)
        assert len(pool._actions) == 4
        await pool.request(request('twinkle/apply_patch', {'patch_cls': 'P'}))
        await pool.request(request('twinkle/set_template', {'template_cls': 'AfterPatch'}))
        await pool.request(request('twinkle/unload_adapter_paths', {'adapter_paths': ['unused']}))
        instance = pool._new_instance()
        await pool.lifecycle.startups[instance.identity]
        replay = [p for identity, p in driver.calls if identity == instance.identity]
        assert [p['endpoint'] for p in replay] == [
            'twinkle/set_template', 'twinkle/add_adapter_to_sampler', 'twinkle/add_adapter_to_sampler',
            'twinkle/add_adapter_to_sampler', 'twinkle/apply_patch', 'twinkle/set_template']
        assert json.loads(replay[0]['body'])['template_cls'] == 'T11'
        assert [(dict(p['headers']).get(b'x-twinkle-session-id'), json.loads(p['body'])['config']['r'])
                for p in replay[1:4]] == [(b'session-a', 4), (b'session-b', 8), (None, 16)]
        assert json.loads(replay[-1]['body'])['template_cls'] == 'AfterPatch'
    finally:
        await pool.shutdown()

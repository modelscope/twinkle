# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import threading
from types import SimpleNamespace
from tests.server.training.helpers import RPC, RuntimeQueue, settle

import pytest

from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.task_queue import TaskQueueMixin
from twinkle_server.model.runtime import TrainingRuntime
from twinkle_server.lifecycle.submit import submit_training_task
from tests.server.training.helpers import create, setup


@pytest.mark.asyncio
async def test_interrupted_backward_fences_the_training_replica_on_first_error():
    from functools import partial

    from ray.exceptions import RayTaskError

    from twinkle.utils.exceptions import DistributedTrainingError
    from twinkle_server.exceptions import BackendBusyError
    from twinkle_server.model.pool.actor import TrainingControllerActor

    controller, state, driver, _ = await setup(min_replicas=1, max_replicas=1)
    training = await create(controller, state, 'affected')
    instance = controller.instances[controller.trainings[training].instance_id]
    queue = RuntimeQueue(controller, state, instance, execution_timeout=5)
    queue.model = SimpleNamespace()
    monitor = TrainingControllerActor.__ray_metadata__.modified_class
    owner = SimpleNamespace(core=controller, driver=driver)
    owner._fail_unhealthy = partial(monitor._fail_unhealthy, owner)
    driver.health = lambda instance: queue.runtime_identity()

    async def fail_backward(cause):
        def worker_error():
            raise RayTaskError('forward_backward', 'rank traceback', cause)

        ref = await queue.schedule_task(
            lambda: queue.call_backend(worker_error),
            model_id=training, token='owner', task_type='forward_backward')
        return await settle(state, ref['request_id'])

    try:
        validation_error = await fail_backward(ValueError('invalid input'))
        assert validation_error['status'] == 'failed'
        assert not (await queue.runtime_identity())['unhealthy']
        assert await queue.call_backend(lambda: 'still accepting') == 'still accepting'

        failure = await fail_backward(DistributedTrainingError('rank 0 backward failed'))
        assert failure['status'] == 'failed'
        assert 'rank 0 backward failed' in failure['failure']['message']
        assert (await queue.runtime_identity())['unhealthy']
        with pytest.raises(BackendBusyError):
            await queue.call_backend(pytest.fail, 'Failed replica accepted another backend call')

        await monitor._check_instance_health(owner, instance)
        await controller.wait_for_jobs()
        assert instance.state == 'STOPPED'
        assert controller.trainings[training].state == 'FAILED'
        await controller.sweep()
        await controller.wait_for_jobs()
        assert controller.residents_ready('small')
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_execution_timeout_keeps_live_thread_and_allocation_quarantined():
    controller, state, runtime, _ = await setup(devices=2)
    identity = await create(controller, state, 1)
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    entered, unblock = threading.Event(), threading.Event()
    runtime.fail_shutdown = True
    def blocking():
        entered.set()
        unblock.wait(3)
    async def operation():
        await queue.call_backend(blocking)
    try:
        ref = await queue.schedule_task(operation, model_id=identity, token='owner', task_type='forward_backward')
        future = await settle(state, ref['request_id'])
        assert entered.is_set() and not unblock.is_set()
        assert future['failure']['reason_code'] == 'execution_timeout'
        for _ in range(100):
            if instance.state == 'QUARANTINED':break
            await asyncio.sleep(0.01)
        assert instance.state == 'QUARANTINED' and runtime.allocations
        assert controller.trainings[identity].pending_operation_ids
        assert queue._model_unhealthy
    finally:
        unblock.set()
        await queue.shutdown_task_queue()
        runtime.fail_shutdown = False
        await controller.sweep()
        await controller.wait_for_jobs()
    assert not runtime.allocations


@pytest.mark.asyncio
async def test_distributed_create_failure_fences_replica_and_rebuilds_resident():
    from functools import partial

    import ray
    from ray.exceptions import RayTaskError
    from torch.distributed import DistBackendError

    from tests.server.state.fake_backend import FakeBackend
    from tests.server.training.helpers import request
    from twinkle_server.exceptions import BackendBusyError
    from twinkle_server.model.pool.actor import TrainingControllerActor

    controller, state, driver, _ = await setup(backend=FakeBackend(), min_replicas=1, max_replicas=1)
    affected = await create(controller, state, 'affected')
    peer = await create(controller, state, 'peer', mode='full')
    replica = controller.instances[controller.trainings[affected].instance_id]
    peer_replica = controller.instances[controller.trainings[peer].instance_id]
    queue = RuntimeQueue(controller, state, replica, execution_timeout=5)
    peer_queue = RuntimeQueue(controller, state, peer_replica)
    original_create, original_stop = driver.create_training, driver.shutdown
    stopping, allow_stop = asyncio.Event(), asyncio.Event()

    @ray.remote(num_cpus=0)
    class Rank:
        def ping(self):
            return True

        def add_adapter(self):
            raise DistBackendError('NCCL CUDA error')

    def reject_adapter():
        raise RayTaskError('add_adapter_to_model', 'worker traceback', ValueError('Invalid LoRA targets'))

    async def initialize():
        await queue.call_backend(lambda: ray.get(rank.add_adapter.remote(), timeout=3))

    async def create_on_runtime(instance, training, parameters):
        if instance is replica:
            await queue._run_lifecycle_operation(initialize, 'initialize_training')
        else:
            await original_create(instance, training, parameters)

    async def shutdown(instance):
        if instance is replica:
            stopping.set()
            await allow_stop.wait()
        await original_stop(instance)

    async def health(_instance):
        return await queue.runtime_identity()

    driver.create_training, driver.shutdown, driver.health = create_on_runtime, shutdown, health
    monitor = TrainingControllerActor.__ray_metadata__.modified_class
    owner = SimpleNamespace(core=controller, driver=driver)
    owner._fail_unhealthy = partial(monitor._fail_unhealthy, owner)
    rank = Rank.remote()
    queue.model = SimpleNamespace(_actors=[rank])
    try:
        assert await asyncio.wait_for(rank.ping.remote(), 20)
        assert not (await queue.runtime_identity())['unhealthy']
        with pytest.raises(RayTaskError):
            await queue.call_backend(reject_adapter)
        assert await queue.call_backend(lambda: 'gate still accepting') == 'gate still accepting'

        ref = await controller.create(request('fatal-create'))
        failure = await settle(state, ref['request_id'])
        assert failure['status'] == 'failed'
        assert 'NCCL CUDA error' in failure['failure']['message']
        assert (await queue.runtime_identity())['unhealthy']
        assert await asyncio.wait_for(rank.ping.remote(), 3)
        with pytest.raises(BackendBusyError):
            await queue.call_backend(pytest.fail, 'Faulted replica must never execute another call')

        await monitor._check_instance_health(owner, replica)
        await asyncio.wait_for(stopping.wait(), 2)
        assert not controller.residents_ready('small')
        assert controller.residents_ready('small-full')
        assert controller.trainings[affected].state == 'CLOSING'
        assert controller.trainings[peer].state == 'ACTIVE'
        assert await peer_queue.call_backend(lambda: 'peer running') == 'peer running'
        await controller.sweep()
        assert set(driver.allocations) == {replica.instance_id, peer_replica.instance_id}

        allow_stop.set()
        await controller.wait_for_jobs()
        assert replica.state == 'STOPPED'
        assert controller.trainings[affected].state == 'FAILED'
        await controller.sweep()
        await controller.wait_for_jobs()
        assert controller.residents_ready('small')
        fresh = await create(controller, state, 'after-recovery')
        assert controller.trainings[fresh].instance_id != replica.instance_id
        assert driver.stopped == [replica.instance_id]
    finally:
        allow_stop.set()
        ray.kill(rank)
        await queue.shutdown_task_queue()
        await peer_queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_tinker_seq_retry_runs_once_and_different_operations_do_not_collide():
    controller, state, runtime, _ = await setup()
    identity = await create(controller, state, 1)
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    counter = []
    async def operation():
        counter.append('executed')
        return {'ok': True}
    try:
        first, retry = await asyncio.gather(*(
            submit_training_task(queue, operation, training_id=identity, seq_id=1,
                                 stream='tinker::forward_backward', token='owner', task_type='forward_backward')
            for _ in range(2)))
        assert first == retry
        assert (await settle(state, first['request_id']))['status'] == 'completed'
        step = await submit_training_task(queue, operation, training_id=identity, seq_id=1,
                                          stream='tinker::optim_step', token='owner', task_type='optim_step')
        assert step['request_id'] != first['request_id']
        await settle(state, step['request_id'])
        assert len(counter) == 2
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_cancelled_queued_operation_releases_ticket_without_business_renewal(monkeypatch):
    import time
    # Freeze wall time as well as the injected business clock; RPC latency is not activity.
    now = time.time()
    monkeypatch.setattr('twinkle_server.task_queue.worker.time.time', lambda: now)
    controller, state, runtime, clock = await setup()
    identity = await create(controller, state, 1)
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    queue._task_queue_config = TaskQueueConfig(execution_timeout=2)
    queue._compute_worker._config = queue._task_queue_config
    entered, unblock = asyncio.Event(), asyncio.Event()
    executions = []
    async def busy():
        entered.set()
        await unblock.wait()
    async def cancelled():
        executions.append('must not run')
    try:
        first = await queue.schedule_task(busy, model_id=identity, token='owner', task_type='forward_backward')
        await entered.wait()
        second = await queue.schedule_task(cancelled, model_id=identity, token='owner', task_type='step')
        assert (await state.cancel_future(second['request_id']))['cancelled']
        clock.now = 9
        unblock.set()
        await settle(state, first['request_id'])
        for _ in range(100):
            if not controller.trainings[identity].pending_operation_ids:break
            await asyncio.sleep(0.01)
        assert not executions and not controller.trainings[identity].pending_operation_ids
        assert controller.trainings[identity].last_activity_at == 9
        assert (await state.get_future(second['request_id']))['status'] == 'cancelled'
    finally:
        unblock.set()
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_readiness_waits_for_real_ray_worker_constructor():
    import ray
    import time
    @ray.remote(num_cpus=0.1)
    class Worker:
        def __init__(self):
            time.sleep(0.3)
            self.loaded = True
        def is_loaded(self):
            return self.loaded
    worker = Worker.remote()
    runtime = TrainingRuntime()
    runtime.model = SimpleNamespace(_actors=[worker])
    try:
        await runtime.wait_for_training_workers()
        assert await worker.is_loaded.remote()
        assert ray._private.state.actors(worker._actor_id.hex())['State'] == 'ALIVE'
    finally:
        ray.kill(worker, no_restart=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['heartbeat', 'max_lifetime'])
async def test_adapter_expiry_preserves_already_queued_work(reason):
    import time
    from datetime import datetime, timedelta, timezone
    from tests.server.state.fake_backend import FakeBackend

    controller, state, runtime, _ = await setup(
        backend=FakeBackend(), adapter_config={'adapter_timeout': 30, 'adapter_max_lifetime': 60})
    identity = await create(controller, state, 'queued-expiry')
    training = controller.trainings[identity]
    queue = RuntimeQueue(controller, state, controller.instances[training.instance_id])
    queue._task_queue_config = TaskQueueConfig(execution_timeout=5)
    queue._compute_worker._config = queue._task_queue_config
    entered, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    executions = []

    async def first():
        entered.set()
        await resume.wait()
        executions.append('first')

    async def second():
        executions.append('second')

    async def notify(*args, **kwargs):
        await controller.finish_operation(*args, **kwargs)
        if not training.pending_operation_ids:
            finished.set()
        return True

    queue._training_controller.finish_operation = RPC(notify)
    try:
        active = await queue.schedule_task(first, model_id=identity, token='owner', task_type='forward_backward')
        await asyncio.wait_for(entered.wait(), 2)
        queued = await queue.schedule_task(second, model_id=identity, token='owner', task_type='step')
        if reason == 'heartbeat':
            session = await state.sessions.get('session')
            session.last_heartbeat = time.time() - 31
            await state.sessions.add('session', session)
        else:
            training.created_at = (datetime.now(timezone.utc) - timedelta(seconds=61)).isoformat()
        await controller.sweep()
        await controller.wait_for_jobs()
        assert identity in runtime.users and len(training.pending_operation_ids) == 2
        resume.set()
        assert (await settle(state, active['request_id']))['status'] == 'completed'
        assert (await settle(state, queued['request_id']))['status'] == 'completed'
        await asyncio.wait_for(finished.wait(), 2)
        await controller.sweep()
        await controller.wait_for_jobs()
        assert executions == ['first', 'second']
        assert training.state == 'EXPIRED' and not runtime.allocations
    finally:
        resume.set()
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_reconciliation_waits_for_admitted_task_to_enter_compute_queue(monkeypatch):
    controller, state, runtime, clock = await setup()
    identity = await create(controller, state, 'slow-queue-commit')
    training = controller.trainings[identity]
    queue = RuntimeQueue(controller, state, controller.instances[training.instance_id])
    runtime.verify_operation = lambda instance, request_id: queue.verify_operation(request_id)
    staged, resume = asyncio.Event(), asyncio.Event()
    original_enqueue = queue._enqueue_prepared_task
    executed = []

    async def slow_enqueue(task):
        staged.set()
        await resume.wait()
        await original_enqueue(task)

    async def step():
        executed.append(True)

    monkeypatch.setattr(queue, '_enqueue_prepared_task', slow_enqueue)
    request_id = 'slow-queue-commit'
    submission = asyncio.create_task(
        queue.schedule_task(step, model_id=identity, token='owner', request_id=request_id, task_type='step')
    )
    try:
        await asyncio.wait_for(staged.wait(), timeout=5)
        clock.now += controller.config.sweep_interval_s + 1
        await controller.sweep()
        await controller.wait_for_jobs()
        assert request_id in training.pending_operation_ids
        assert await state.get_future(request_id) is None

        resume.set()
        assert (await submission)['request_id'] == request_id
        assert (await settle(state, request_id))['status'] == 'completed'
        assert executed == [True]
    finally:
        resume.set()
        await asyncio.gather(submission, return_exceptions=True)
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_lost_finish_notification_is_reconciled_without_stopping_compute():
    controller, state, runtime, clock = await setup()
    identity = await create(controller, state, 'lost-notification')
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    async def lost(*args, **kwargs):
        raise RuntimeError('Completion RPC lost')
    queue._training_controller.finish_operation = RPC(lost)
    async def status(instance, request_id):
        return await queue.verify_operation(request_id)
    runtime.verify_operation = status
    async def compute():
        return {'updated': True}
    try:
        ref = await queue.schedule_task(compute, model_id=identity, token='owner', task_type='step')
        assert (await settle(state, ref['request_id']))['status'] == 'completed'
        assert controller.trainings[identity].pending_operation_ids
        clock.now = 6
        await controller.sweep()
        await controller.wait_for_jobs()
        assert not controller.trainings[identity].pending_operation_ids
        assert controller.trainings[identity].state == 'ACTIVE' and not queue._model_unhealthy
        clock.now += 11
        await controller.sweep()
        await controller.wait_for_jobs()
        assert not runtime.allocations
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault,executed', [('queue_timeout', False), ('unknown_start_ack', False),
                                         ('backend_error', True)])
async def test_lost_failure_notification_uses_actual_execution_facts(fault, executed, monkeypatch):
    from tests.server.state.fake_backend import FakeBackend
    controller, state, runtime, clock = await setup(backend=FakeBackend())
    identity = await create(controller, state, fault)
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)

    async def lost(*args, **kwargs):
        raise ConnectionError('Completion RPC lost')

    queue._training_controller.finish_operation = RPC(lost)
    runtime.verify_operation = lambda instance, request_id: queue.verify_operation(request_id)
    ran = []

    async def operation():
        ran.append(True)
        raise ValueError('executed backend error')

    if fault == 'queue_timeout':
        queue._compute_worker._config = TaskQueueConfig(queue_timeout=0)
    elif fault == 'unknown_start_ack':
        start = state.try_start_future

        async def lose_ack(request_id):
            assert await start(request_id)
            raise ConnectionError('start acknowledgement lost')

        monkeypatch.setattr(state, 'try_start_future', lose_ack)
    try:
        clock.now = 7
        ref = await queue.schedule_task(operation, model_id=identity, token='owner', task_type='step')
        assert (await settle(state, ref['request_id']))['status'] == 'failed'
        for _ in range(100):
            if not queue._compute_worker.has_task(ref['request_id']):
                break
            await asyncio.sleep(0.01)
        outcome = await queue.verify_operation(ref['request_id'])
        assert outcome['state'] == 'finished' and outcome['executed'] is executed
        assert bool(ran) is executed
        assert controller.trainings[identity].pending_operation_ids
        clock.now = 13  # Admission at 7 must age past the five-second reconciliation interval.
        await controller.sweep()
        await controller.wait_for_jobs()
        training = controller.trainings[identity]
        assert not training.pending_operation_ids
        assert (training.last_activity_at > 6) is executed
        if not executed:
            clock.now = 14
            await controller.sweep()
            await controller.wait_for_jobs()
            assert training.state == 'EXPIRED'
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_execution_facts_expire_without_future_status_guessing(monkeypatch):
    from tests.server.state.fake_backend import FakeBackend
    controller, state, runtime, _ = await setup(backend=FakeBackend())
    identity = await create(controller, state, 'facts-expire')
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)

    async def lost(*args, **kwargs):
        raise ConnectionError('Completion RPC lost')

    queue._training_controller.finish_operation = RPC(lost)
    try:
        ref = await queue.schedule_task(lambda: asyncio.sleep(0), model_id=identity, token='owner', task_type='step')
        await settle(state, ref['request_id'])
        worker = queue._compute_worker
        for _ in range(100):
            if not worker.has_task(ref['request_id']):
                break
            await asyncio.sleep(0.01)
        outcome = worker.get_task_outcome(ref['request_id'])
        assert outcome['executed']
        monkeypatch.setattr('twinkle_server.task_queue.worker.time.time',
                            lambda: outcome['finished_at'] + worker._config.absolute_future_ttl(1) + 1)
        assert (await queue.verify_operation(ref['request_id']))['state'] == 'missing'
        assert not worker._task_outcomes
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
async def test_completion_write_failure_retains_ticket_and_execution_fact(monkeypatch):
    from tests.server.state.fake_backend import FakeBackend
    controller, state, runtime, clock = await setup(backend=FakeBackend())
    identity = await create(controller, state, 'finish-write')
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    runtime.verify_operation = lambda instance, request_id: queue.verify_operation(request_id)
    save = controller.store.save_training
    failed = False

    async def fail_completion(record):
        nonlocal failed
        if record.state == 'ACTIVE' and not record.pending_operation_ids and not failed:
            failed = True
            raise ConnectionError('completion write failed')
        await save(record)

    monkeypatch.setattr(controller.store, 'save_training', fail_completion)
    try:
        clock.now = 7
        ref = await queue.schedule_task(lambda: asyncio.sleep(0), model_id=identity, token='owner', task_type='step')
        await settle(state, ref['request_id'])
        for _ in range(100):
            if not queue._compute_worker.has_task(ref['request_id']):
                break
            await asyncio.sleep(0.01)
        for _ in range(100):
            if failed:
                break
            await asyncio.sleep(0.01)
        training = controller.trainings[identity]
        assert failed and ref['request_id'] in training.pending_operation_ids
        assert training.last_activity_at == 0
        assert queue._compute_worker.get_task_outcome(ref['request_id'])['executed']
        clock.now = 13
        await controller.sweep()
        await controller.wait_for_jobs()
        assert not training.pending_operation_ids and 6 < training.last_activity_at <= 13
        followup = await queue.schedule_task(lambda: asyncio.sleep(0), model_id=identity, token='owner', task_type='step')
        await settle(state, followup['request_id'])
        for _ in range(100):
            if queue._compute_worker.get_task_outcome(followup['request_id']) is None:
                break
            await asyncio.sleep(0.01)
        assert queue._compute_worker.get_task_outcome(followup['request_id']) is None
    finally:
        await queue.shutdown_task_queue()
        await controller.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('managed', [True, False], ids=['managed', 'external'])
async def test_serial_restore_partial_apply_fences_runtime(tmp_path, managed):
    from functools import partial
    from twinkle_server.exceptions import BackendBusyError
    from twinkle_server.model.checkpoint import restore_checkpoint_weights

    controller, state, runtime, _ = await setup()
    identity = await create(controller, state, 'partial-restore')
    instance = controller.instances[controller.trainings[identity].instance_id]
    queue = RuntimeQueue(controller, state, instance)
    applied = []
    runtime.fail_shutdown = True

    def load():
        applied.append('weights')
        raise ValueError('optimizer failed after weights changed')

    try:
        queue.model = SimpleNamespace(checkpoint_io=lambda op: load())
        restore = partial(restore_checkpoint_weights, queue, 'load',
                          managed_directory=tmp_path if managed else None)
        task = await queue.schedule_task(restore, model_id=identity, token='owner', checkpoint_kind='restore')
        assert (await settle(state, task['request_id']))['status'] == 'failed'
        assert applied == ['weights']
        with pytest.raises(BackendBusyError):
            await queue.call_backend(applied.append, 'peer')
        assert queue._model_unhealthy
        async with asyncio.timeout(3):
            while instance.state != 'QUARANTINED':
                await asyncio.sleep(0.01)
    finally:
        await queue.shutdown_task_queue()
        runtime.fail_shutdown = False
        await controller.shutdown()

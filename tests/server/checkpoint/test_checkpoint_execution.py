# Copyright (c) ModelScope Contributors. All rights reserved.

"""Exercise checkpoint ownership, publication and replica admission."""
import asyncio
import errno
import threading
from functools import partial, partialmethod
from pathlib import Path
from types import SimpleNamespace

import pytest
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.checkpoint import scratch as scratch_module
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.model.checkpoint import (allow_checkpoint_peer_compute, restore_checkpoint_weights,
                                            save_checkpoint_weights)
from twinkle_server.task_queue.backend_gate import BackendGate
from twinkle_server.task_queue.types import CheckpointExecution, checkpoint_execution

from tests.server.task_queue.helpers import _DummyQueue


@pytest.fixture
def scratch_root(tmp_path, monkeypatch):
    root = tmp_path / 'scratch'
    monkeypatch.setenv('TWINKLE_CHECKPOINT_SCRATCH_DIR', str(root))
    monkeypatch.setattr(scratch_module, '_MAX_FREE_DISK_HEADROOM', 10)
    monkeypatch.setattr('twinkle_server.checkpoint.checkpoint_manager.save_reservation_bytes', lambda: 64)
    return root


async def _terminal(queue, request_id):
    async with asyncio.timeout(4):
        while True:
            record = await queue.state.get_future(request_id)
            if record['status'] in ('failed', 'completed'):
                return record
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_write', [False, True])
async def test_direct_save_serializes_peer_training_and_publishes_only_on_success(fail_write, tmp_path, monkeypatch):
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('one-token')
    manager.training_run_manager._write_info('training-a', {'base_model': 'test-model'})
    public = manager.get_ckpt_dir('training-a', 'weights/same-step')

    async def old_save(name, output_dir):
        path = Path(output_dir) / name
        path.mkdir()
        (path / 'weights').write_text('old')
        return str(path)

    old_uri, old_path = await manager.save_training('training-a', 'same-step', old_save)
    queue = _DummyQueue()
    queue.enable_compute_worker()
    gate = BackendGate(enable_admission_gate=True)
    release_write = threading.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()
    events = []

    def write(name, output_dir):
        pending = Path(output_dir)
        assert pending.parent == public.parent and pending.name.startswith('.pending-')
        destination = pending / name
        destination.mkdir()
        (destination / 'weights').write_text('new')
        loop.call_soon_threadsafe(entered.set)
        assert release_write.wait(5)
        if fail_write:
            raise OSError('injected write failure')
        return str(destination)

    service = SimpleNamespace(model=SimpleNamespace(checkpoint_io=lambda op, **kw: write(**kw)), call_backend=gate.call)

    async def save():
        uri, path = await manager.save_training(
            'training-a', 'same-step', partial(save_checkpoint_weights, service))
        return {'uri': uri, 'path': path}

    async def train_peer():
        await gate.call(events.append, 'peer-step')

    try:
        active = await queue.schedule_task(save, model_id='training-a', token='one-token',
                                           task_type='save', checkpoint_kind='save')
        await asyncio.wait_for(entered.wait(), 4)
        peer = await queue.schedule_task(train_peer, model_id='training-b', token='one-token')
        assert (public / 'weights').read_text() == 'old'
        assert (await queue.state.get_future(peer['request_id']))['status'] == 'queued'
        release_write.set()
        result = await _terminal(queue, active['request_id'])
        assert (await _terminal(queue, peer['request_id']))['status'] == 'completed'
        assert events == ['peer-step']
        assert (public / 'weights').read_text() == ('old' if fail_write else 'new')
        assert manager.resolve_checkpoint_dir(old_uri) == old_path
        assert not list(public.parent.glob('.pending-*'))
        if fail_write:
            assert result['status'] == 'failed'
            assert 'injected write failure' in result['failure']['message']
        else:
            assert result['result'] == {'uri': old_uri, 'path': old_path}
    finally:
        release_write.set()
        await queue._compute_worker.stop()
        gate.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_publish', [False, True])
async def test_save_releases_peer_compute_while_publishing(tmp_path, monkeypatch, scratch_root, fail_publish):
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('one-token')
    for name in ('training-a', 'training-b'):
        manager.training_run_manager._write_info(name, {'base_model': 'test-model'})
    source = tmp_path / 'restore-source'
    source.mkdir()
    (source / 'weights').write_bytes(bytes(64))
    free = 1024
    monkeypatch.setattr(scratch_module.shutil, 'disk_usage', lambda _root: SimpleNamespace(total=200, free=free))
    staged = []
    queue = _DummyQueue()
    queue.enable_compute_worker()
    gate = BackendGate(enable_admission_gate=True)
    loop = asyncio.get_running_loop()
    copying, resume_copy = asyncio.Event(), threading.Event()
    same_training = asyncio.Event()
    publish = manager._publish_training_snapshot

    def slow_publish(model_id, name, snapshot):
        assert snapshot.is_relative_to(scratch_root)
        loop.call_soon_threadsafe(copying.set)
        assert resume_copy.wait(5)
        if fail_publish:
            raise OSError('storage unavailable')
        return publish(model_id, name, snapshot)

    monkeypatch.setattr(manager, '_publish_training_snapshot', slow_publish)

    def write(_operation, *, name, output_dir, _checkpoint_scratch):
        assert Path(output_dir) == _checkpoint_scratch
        staged.append(name)
        with scratch_module.pin_checkpoint_scratch(_checkpoint_scratch):
            path = Path(output_dir, name)
            path.mkdir()
            (path / 'weights').write_text('complete')
            return str(path)

    service = SimpleNamespace(node_local_checkpoints=True, call_backend=gate.call,
                              model=SimpleNamespace(checkpoint_io=write))

    async def save(training_id='training-a', name='step'):
        uri, _ = await manager.save_training(training_id, name, partial(save_checkpoint_weights, service),
                                             allow_peer_compute=allow_checkpoint_peer_compute(service, True))
        return uri

    async def train_peer():
        return await gate.call(lambda: 'peer advanced')

    async def train_same():
        same_training.set()

    try:
        saving = await queue.schedule_task(save, model_id='training-a', checkpoint_kind='save')
        await asyncio.wait_for(copying.wait(), 4)
        free = 73
        save_b = partial(save, 'training-b', 'step-b')
        restore_b = partial(restore_checkpoint_weights, service, 'resume_from_checkpoint', str(source),
                            managed_directory=source)
        for call, kind in ((save_b, 'save'), (restore_b, 'restore')):
            request = await queue.schedule_task(call, model_id='training-b', checkpoint_kind=kind)
            rejected = await _terminal(queue, request['request_id'])
            assert rejected['status'] == 'failed'
            assert rejected['failure']['reason_code'] == 'checkpoint_scratch_unavailable'
        assert staged == ['step']
        later = await queue.schedule_task(train_same, model_id='training-a')
        peer = await queue.schedule_task(train_peer, model_id='training-b')
        assert (await _terminal(queue, peer['request_id']))['result'] == 'peer advanced'
        assert not same_training.is_set()
        assert not manager.get_ckpt_dir('training-a', 'weights/step').exists()
        assert (await queue.state.get_future(saving['request_id']))['status'] == 'running'
        resume_copy.set()
        final = await _terminal(queue, saving['request_id'])
        await _terminal(queue, later['request_id'])
        assert same_training.is_set()
        assert final['status'] == ('failed' if fail_publish else 'completed')
        assert manager.get_ckpt_dir('training-a', 'weights/step').exists() != fail_publish
        if not fail_publish:
            free = 1024
            retry = await queue.schedule_task(save_b, model_id='training-b', checkpoint_kind='save')
            assert (await _terminal(queue, retry['request_id']))['status'] == 'completed'
            assert manager.get_ckpt_dir('training-b', 'weights/step-b').exists()
        assert not list(scratch_root.glob('*/checkpoint-*'))
    finally:
        resume_copy.set()
        await queue._compute_worker.stop()
        gate.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_read', [False, True])
async def test_restore_reads_checkpoint_while_peer_advances(tmp_path, monkeypatch, scratch_root, fail_read):
    import shutil

    source = tmp_path / 'step'
    source.mkdir()
    (source / 'weights').write_text('committed')
    queue = _DummyQueue()
    queue.enable_compute_worker()
    gate = BackendGate(enable_admission_gate=True)
    loop = asyncio.get_running_loop()
    reading, finish_read = asyncio.Event(), threading.Event()
    copy_tree = shutil.copytree
    operations = []

    def slow_copy(checkpoint, local, *args, **kwargs):
        assert checkpoint == source
        loop.call_soon_threadsafe(reading.set)
        assert finish_read.wait(5)
        if fail_read:
            raise OSError('injected NAS read failure')
        return copy_tree(checkpoint, local, *args, **kwargs)

    def apply(operation, local, *, _checkpoint_scratch):
        assert operation == 'resume_from_checkpoint'
        assert Path(local).is_relative_to(scratch_root)
        with scratch_module.pin_checkpoint_scratch(_checkpoint_scratch):
            assert (Path(local) / 'weights').read_text() == 'committed'
            operations.append('apply')

    monkeypatch.setattr(shutil, 'copytree', slow_copy)
    service = SimpleNamespace(node_local_checkpoints=True, call_backend=gate.call,
                              model=SimpleNamespace(checkpoint_io=apply))
    restore = partial(restore_checkpoint_weights, service, 'resume_from_checkpoint', str(source),
                      managed_directory=source)

    async def record_step(name):
        await gate.call(operations.append, name)

    try:
        active = await queue.schedule_task(restore, model_id='training-a', checkpoint_kind='restore')
        await asyncio.wait_for(reading.wait(), 4)
        same = await queue.schedule_task(partial(record_step, 'same'), model_id='training-a')
        peer = await queue.schedule_task(partial(record_step, 'peer'), model_id='training-b')
        assert (await _terminal(queue, peer['request_id']))['status'] == 'completed'
        assert operations == ['peer']
        assert (await queue.state.get_future(same['request_id']))['status'] == 'queued'
        finish_read.set()
        final = await _terminal(queue, active['request_id'])
        assert final['status'] == ('failed' if fail_read else 'completed')
        assert (await _terminal(queue, same['request_id']))['status'] == 'completed'
        assert operations == (['peer', 'same'] if fail_read else ['peer', 'apply', 'same'])
    finally:
        finish_read.set()
        await queue._compute_worker.stop()
        gate.shutdown()


@pytest.mark.asyncio
async def test_checkpoint_timeout_settles_future_before_releasing_its_queue():
    queue = _DummyQueue()
    queue._task_queue_config = TaskQueueConfig(execution_timeout=0.2)
    queue.enable_compute_worker()
    started, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def restore():
        checkpoint_execution.get().io_started.set()
        started.set()
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await release.wait()

    async def step():
        return 'advanced'

    try:
        active = await queue.schedule_task(restore, model_id='training-a', checkpoint_kind='restore')
        await asyncio.wait_for(started.wait(), 2)
        same = await queue.schedule_task(step, model_id='training-a')
        peer = await queue.schedule_task(step, model_id='training-b')
        await asyncio.wait_for(draining.wait(), 2)
        result = await _terminal(queue, active['request_id'])
        assert result['status'] == 'failed' and result['failure']['reason_code'] == 'execution_timeout'
        assert (await _terminal(queue, peer['request_id']))['result'] == 'advanced'
        assert (await queue.state.get_future(same['request_id']))['status'] == 'queued'
        release.set()
        assert (await _terminal(queue, same['request_id']))['result'] == 'advanced'
    finally:
        release.set()
        await queue._compute_worker.stop()


@pytest.mark.asyncio
async def test_queued_request_expires_before_active_backend_returns():
    queue = _DummyQueue()
    queue._task_queue_config = TaskQueueConfig(queue_timeout=0.05)
    queue.enable_compute_worker()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def active():
        entered.set()
        await release.wait()

    async def queued():
        pytest.fail('Expired work must never run.')

    try:
        running = await queue.schedule_task(active, model_id='training-a')
        await asyncio.wait_for(entered.wait(), 2)
        waiting = await queue.schedule_task(queued, model_id='training-b')
        result = await _terminal(queue, waiting['request_id'])
        assert result['status'] == 'failed'
        assert 'Queue timeout exceeded' in result['failure']['message']
        assert (await queue.state.get_future(running['request_id']))['status'] == 'running'
        assert queue._compute_worker.total_queued() == 0
    finally:
        release.set()
        await queue._compute_worker.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize('apply_started', [False, True])
async def test_restore_deadline_fences_only_after_dispatch(tmp_path, apply_started):
    from twinkle_server.exceptions import BackendBusyError

    gate = BackendGate(enable_admission_gate=True)
    loop = asyncio.get_running_loop()
    entered, apply_entered = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    deadline = asyncio.timeout(None)
    execution = CheckpointExecution()

    def block(signal):
        loop.call_soon_threadsafe(signal.set)
        assert release.wait(5)

    service = SimpleNamespace(
        node_local_checkpoints=False,
        model=SimpleNamespace(checkpoint_io=lambda op: block(apply_entered)), call_backend=gate.call)

    async def apply():
        token = checkpoint_execution.set(execution)
        try:
            async with deadline:
                await restore_checkpoint_weights(service, 'load', managed_directory=tmp_path)
        finally:
            checkpoint_execution.reset(token)

    peer = None
    if not apply_started:
        peer = asyncio.create_task(gate.call(block, entered))
        await asyncio.wait_for(entered.wait(), 2)
    task = asyncio.create_task(apply())
    try:
        if apply_started:
            await asyncio.wait_for(apply_entered.wait(), 2)
        else:
            await asyncio.sleep(0)
        deadline.reschedule(loop.time())
        if apply_started:
            await asyncio.wait_for(gate._poisoned.wait(), 2)
            assert not task.done()
            release.set()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), 2)
        assert apply_entered.is_set() is apply_started
        assert execution.backend_unsafe is apply_started
        if apply_started:
            with pytest.raises(BackendBusyError):
                await gate.call(pytest.fail, 'A restore that lost its result must fence the replica')
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        if peer is not None:
            await peer
        gate.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('rank_error', [True, False], ids=['rank-error', 'ray-deadline'])
async def test_nas_save_retains_staging_until_last_ray_writer_exits(tmp_path, monkeypatch, rank_error):
    import ray
    from twinkle_server.model.backends.checkpoint_io import CheckpointIOMixin

    import twinkle.infra as infra
    from twinkle.infra._ray.ray_helper import LazyCollect

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('one-token')
    manager.training_run_manager._write_info('run', {'base_model': 'test-model'})
    marker, release = tmp_path / 'writing', tmp_path / 'release'
    loop = asyncio.get_running_loop()
    draining = asyncio.Event()

    @ray.remote(num_cpus=0)
    class Writer(CheckpointIOMixin):
        def __init__(self, fail):
            self.fail = fail

        def ready(self):
            return True

        def save(self, *, name, output_dir):
            import time

            directory = Path(output_dir, name)
            directory.mkdir(exist_ok=True)
            start = time.monotonic()
            if self.fail is None:
                return
            if self.fail:
                while not marker.exists() and time.monotonic() - start < 10:
                    time.sleep(0.01)
                assert marker.exists()
                raise OSError(errno.ENOSPC, 'rank failed to write')
            (directory / 'rank-one').write_text('part')
            marker.touch()
            while not release.exists() and time.monotonic() - start < 10:
                time.sleep(0.01)
            assert release.exists()
            (directory / 'rank-one').write_text('complete')

    first, second = Writer.remote(True if rank_error else None), Writer.remote(False)
    driver = CheckpointIOMixin()
    driver._actors = [first, second]
    monkeypatch.setattr(infra, '_mode', 'ray')
    driver._dispatch_checkpoint('ready').result(timeout=120)
    if not rank_error:
        monkeypatch.setattr(LazyCollect, 'result', partialmethod(LazyCollect.result, timeout=0.1))
    wait = ray.wait

    def observe_wait(*args, **kwargs):
        if kwargs.get('num_returns') == 2:
            loop.call_soon_threadsafe(draining.set)
        return wait(*args, **kwargs)

    monkeypatch.setattr(ray, 'wait', observe_wait)
    gate = BackendGate(enable_admission_gate=True)

    service = SimpleNamespace(model=driver, call_backend=gate.call)
    saving = asyncio.create_task(manager.save_training('run', 'step', partial(save_checkpoint_weights, service)))
    try:
        await asyncio.wait_for(draining.wait(), 20)
        async with asyncio.timeout(10):
            while not marker.exists():
                await asyncio.sleep(0.01)
        assert not saving.done()
        save_dir = Path(manager.get_save_dir('run'))
        pending, = save_dir.glob('.pending-*')
        assert (pending / 'step' / 'rank-one').read_text() == 'part'
        release.touch()
        expected = ray.exceptions.RayTaskError if rank_error else ray.exceptions.GetTimeoutError
        with pytest.raises(expected, match='rank failed to write' if rank_error else None):
            await saving
        assert not pending.exists()
        assert not manager.get_ckpt_dir('run', 'weights/step').exists()
    finally:
        release.touch()
        await asyncio.gather(saving, return_exceptions=True)
        gate.shutdown()
        ray.kill(first)
        ray.kill(second)


@pytest.mark.asyncio
@pytest.mark.parametrize('partial_apply', [False, True])
async def test_unconfirmed_ray_call_or_partial_apply_fences_next_backend_call(partial_apply):
    from ray.exceptions import GetTimeoutError
    from twinkle_server.exceptions import BackendBusyError

    gate = BackendGate(enable_admission_gate=True)
    execution = CheckpointExecution()
    token = checkpoint_execution.set(execution)

    state = []
    def ray_wait():
        if partial_apply:
            state.append('weights changed')
            raise ValueError('optimizer load failed')
        raise GetTimeoutError('Rank reply missing')

    try:
        with pytest.raises(ValueError if partial_apply else GetTimeoutError):
            await gate.call(ray_wait, fence_on_error=partial_apply)
        assert bool(state) == partial_apply
        assert execution.backend_unsafe
        with pytest.raises(BackendBusyError):
            await gate.call(pytest.fail, 'New compute must not start before the replica is fenced')
    finally:
        checkpoint_execution.reset(token)
        gate.shutdown()

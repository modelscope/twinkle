"""Exercise checkpoint staging, publication and peer training on one worker."""
import asyncio
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.server.task_queue.helpers import _DummyQueue
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.model.checkpoint import restore_checkpoint_weights, save_checkpoint_weights
from twinkle_server.task_queue.backend_gate import BackendGate
from twinkle_server.task_queue.types import CheckpointExecution, checkpoint_execution


async def _terminal(queue, request_id):
    async with asyncio.timeout(4):
        while True:
            record = await queue.state.get_future(request_id)
            if record['status'] in ('failed', 'completed'):
                return record
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_write', [False, True])
async def test_slow_training_save_allows_peer_rollout_and_step(fail_write, tmp_path, monkeypatch):
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('one-token', client_type='twinkle')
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
    allow_stage = threading.Event()
    staging = asyncio.Event()
    loop = asyncio.get_running_loop()
    sealed_path = loop.create_future()
    write = loop.create_future()
    events = []

    def stage_server_checkpoint(name, checkpoint_kind):
        loop.call_soon_threadsafe(staging.set)
        assert allow_stage.wait(5)
        return [('rank-node', 'local-dir')]

    def copy_rank(node, local_root, *, name, shared_dir):
        assert (node, local_root) == ('rank-node', 'local-dir')
        sealed_path.set_result(Path(shared_dir) / name)
        return write

    monkeypatch.setattr('twinkle_server.model.checkpoint.copy_rank_checkpoint', copy_rank)

    service = SimpleNamespace(model=SimpleNamespace(stage_server_checkpoint=stage_server_checkpoint),
                              call_backend=gate.call)

    async def save():
        uri, path = await manager.save_training(
            'training-a', 'same-step', partial(save_checkpoint_weights, service))
        return {'uri': uri, 'path': path}

    async def rollout_export():
        await gate.call(events.append, 'peer-export')

    async def train():
        await gate.call(events.append, 'peer-step')

    async def follow_save():
        events.append('peer-save')

    async def owner_step():
        events.append('owner-step')

    try:
        active = await queue.schedule_task(save, model_id='training-a', token='one-token',
                                           task_type='save', checkpoint_kind='training')
        await asyncio.wait_for(staging.wait(), 4)
        next_owner = await queue.schedule_task(owner_step, model_id='training-a', token='one-token')
        await queue.schedule_task(rollout_export, model_id='training-b', token='one-token',
                                  checkpoint_kind='sampler')
        next_peer = await queue.schedule_task(train, model_id='training-b', token='one-token')
        next_save = await queue.schedule_task(follow_save, model_id='training-b', token='one-token',
                                              checkpoint_kind='training')
        assert not events
        allow_stage.set()
        assert (await _terminal(queue, next_peer['request_id']))['status'] == 'completed'
        assert (await queue.state.get_future(active['request_id']))['status'] == 'running'
        assert events == ['peer-export', 'peer-step']
        assert (public / 'weights').read_text() == 'old'

        destination = sealed_path.result()
        destination.mkdir()
        (destination / 'weights').write_text('new')
        if fail_write:
            write.set_exception(OSError('injected write failure'))
        else:
            write.set_result(None)
        result = await _terminal(queue, active['request_id'])
        assert (await _terminal(queue, next_save['request_id']))['status'] == 'completed'
        assert (await _terminal(queue, next_owner['request_id']))['status'] == 'completed'
        assert set(events) == {'peer-export', 'peer-step', 'peer-save', 'owner-step'}
        assert (public / 'weights').read_text() == ('old' if fail_write else 'new')
        assert manager.resolve_checkpoint_dir(old_uri) == old_path
        assert not list(public.parent.glob('.pending-*'))
        if fail_write:
            assert result['status'] == 'failed'
            assert 'injected write failure' in result['failure']['message']
        else:
            assert result['result'] == {'uri': old_uri, 'path': old_path}
    finally:
        allow_stage.set()
        if not write.done():
            write.set_result(None)
        await queue._compute_worker.stop()
        gate.shutdown()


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
async def test_slow_restore_allows_peer_training_before_apply(tmp_path, monkeypatch):
    queue = _DummyQueue()
    queue.enable_compute_worker()
    source = tmp_path / 'checkpoint'
    source.mkdir()
    read = asyncio.get_running_loop().create_future()
    io_started, peer_step = asyncio.Event(), asyncio.Event()
    restore_ids, events = [], []

    async def prefetch_server_checkpoint(*, checkpoint_dir, restore_id):
        assert checkpoint_dir == str(source.resolve())
        restore_ids.append(restore_id)
        io_started.set()
        return [('rank-node', 'local-dir', 'optimizer.safetensors')]

    monkeypatch.setattr('twinkle_server.model.checkpoint.prefetch_rank_checkpoint', lambda *args, **kwargs: read)

    async def restore_server_checkpoint(*, restore_id, resume, adapter_name):
        assert restore_ids == [restore_id]
        assert resume and adapter_name == 'training-a'
        events.append('apply')
        return {'cur_step': 17}

    async def call_backend(method, **kwargs):
        return await method(**kwargs)

    async def fallback():
        pytest.fail('An owned Megatron restore must prefetch its checkpoint.')

    service = SimpleNamespace(
        model=SimpleNamespace(prefetch_server_checkpoint=prefetch_server_checkpoint,
                              restore_server_checkpoint=restore_server_checkpoint),
        call_backend=call_backend)

    async def restore():
        return await restore_checkpoint_weights(self=service, checkpoint_dir=source, resume=True,
                                                fallback=fallback, adapter_name='training-a')

    async def train_peer():
        events.append('peer-step')
        peer_step.set()

    async def train_owner():
        events.append('owner-step')

    try:
        active = await queue.schedule_task(restore, model_id='training-a', task_type='resume',
                                           checkpoint_kind='restore')
        await asyncio.wait_for(io_started.wait(), 4)
        owner = await queue.schedule_task(train_owner, model_id='training-a')
        await queue.schedule_task(train_peer, model_id='training-b')
        await asyncio.wait_for(peer_step.wait(), 4)
        assert (await queue.state.get_future(active['request_id']))['status'] == 'running'
        assert events == ['peer-step']
        read.set_result(None)
        assert (await _terminal(queue, active['request_id']))['result'] == {'cur_step': 17}
        assert (await _terminal(queue, owner['request_id']))['status'] == 'completed'
        assert events == ['peer-step', 'apply', 'owner-step']
    finally:
        if not read.done():
            read.set_result(None)
        await queue._compute_worker.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize('apply_started', [False, True])
async def test_checkpoint_marks_unconfirmed_only_after_backend_dispatch(apply_started):
    gate = BackendGate(enable_admission_gate=True)
    loop = asyncio.get_running_loop()
    entered, apply_entered = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    deadline = asyncio.timeout(None)
    execution = CheckpointExecution()

    def block(signal):
        loop.call_soon_threadsafe(signal.set)
        assert release.wait(5)

    async def apply():
        token = checkpoint_execution.set(execution)
        try:
            async with deadline:
                await gate.call(block, apply_entered)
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
            await asyncio.sleep(0)  # Enter the timeout and wait on the peer's gate.
        deadline.reschedule(loop.time())
        with pytest.raises(TimeoutError):
            await task
        assert apply_entered.is_set() is apply_started
        assert execution.backend_unconfirmed is apply_started
    finally:
        release.set()
        if peer is not None:
            await peer
        gate.shutdown()


@pytest.mark.asyncio
async def test_checkpoint_ray_wait_timeout_fences_next_backend_call():
    from ray.exceptions import GetTimeoutError
    from twinkle_server.exceptions import BackendBusyError

    gate = BackendGate(enable_admission_gate=True)
    execution = CheckpointExecution()
    token = checkpoint_execution.set(execution)

    def ray_wait():
        raise GetTimeoutError('Rank reply missing')

    try:
        with pytest.raises(GetTimeoutError):
            await gate.call(ray_wait)
        assert execution.backend_unconfirmed
        with pytest.raises(BackendBusyError):
            await gate.call(pytest.fail, 'New compute must not start before the replica is fenced')
    finally:
        checkpoint_execution.reset(token)
        gate.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(('world_size', 'fail_stage'), [(1, False), (2, False), (2, True)])
async def test_ray_rank_local_checkpoint_transfer_uses_only_the_ranks_optimizer(
    tmp_path, monkeypatch, world_size, fail_stage,
):
    import ray

    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.infra.dispatch import _collect_func
    from twinkle.model.megatron.checkpoint_io import copy_rank_checkpoint, prefetch_rank_checkpoint
    from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel

    model = MultiLoraMegatronModel

    @ray.remote
    class Rank:
        def __init__(self, rank):
            self.rank = rank

        def save(self, name, output_dir):
            stage = Path(output_dir) / name
            optimizer = Path(self._rank_local_optimizer_path(stage))
            optimizer.write_text(str(self.rank))
            optimizer.with_suffix('.safetensors.json').write_text(str(self.rank))
            if self.rank == 0:
                (stage / 'adapter_config.json').write_text('{}')

        def _rank_local_optimizer_path(self, checkpoint_dir):
            return str(Path(checkpoint_dir) / f'optimizer_rank_{self.rank}.safetensors')

        def stage(self, name, checkpoint_kind):
            return model.stage_server_checkpoint.__wrapped__(self, name, checkpoint_kind)

        def fail_stage(self, prepared):
            assert Path(prepared[0][1]).is_dir()
            raise OSError('injected rank-stage failure')

        def prefetch(self, source):
            return model.prefetch_server_checkpoint.__wrapped__(self, source, 'test-read')

        def prefetched_files(self):
            _, directory = self._server_checkpoint_read
            try:
                return sorted(path.name for path in Path(directory.name).iterdir())
            finally:
                directory.cleanup()

    def collect(method, receipts):
        return RayHelper.do_get_and_collect_func(_collect_func, method._collect, receipts, None, timeout=30)()

    ranks = [Rank.remote(rank) for rank in range(world_size)]
    try:
        if fail_stage:
            manager = create_checkpoint_manager('review-token', client_type='twinkle')
            monkeypatch.setattr(
                'twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
            manager.training_run_manager._write_info('run', {'base_model': 'test-model'})
            launch = []

            async def call_backend(method, *, name, checkpoint_kind):
                prepared = ranks[0].stage.remote(name, checkpoint_kind)
                failed = ranks[1].fail_stage.remote(prepared)
                return await asyncio.to_thread(collect, model.stage_server_checkpoint, [prepared, failed])

            def copy_rank(*args, **kwargs):
                launch.append(args)
                return copy_rank_checkpoint(*args, **kwargs)

            monkeypatch.setattr('twinkle_server.model.checkpoint.copy_rank_checkpoint', copy_rank)
            service = SimpleNamespace(model=model, call_backend=call_backend)
            token = checkpoint_execution.set(CheckpointExecution('training'))
            try:
                with pytest.raises(ray.exceptions.RayTaskError, match='injected rank-stage failure'):
                    await manager.save_training('run', 'step', partial(save_checkpoint_weights, service))
            finally:
                checkpoint_execution.reset(token)
            assert launch == []
            assert not manager.get_ckpt_dir('run', 'weights/step').exists()
            assert not list(Path(manager.get_save_dir('run')).glob('.pending-*'))
            return

        staged = await asyncio.to_thread(
            collect, model.stage_server_checkpoint, [actor.stage.remote('step', 'training') for actor in ranks])
        await asyncio.wait_for(asyncio.gather(
            *(copy_rank_checkpoint(*rank, name='step', shared_dir=str(tmp_path)) for rank in staged)), 30)
        checkpoint = tmp_path / 'step'
        assert len(list(checkpoint.iterdir())) == 1 + 2 * world_size
        prepared = await asyncio.to_thread(
            collect, model.prefetch_server_checkpoint, [actor.prefetch.remote(str(checkpoint)) for actor in ranks])
        await asyncio.wait_for(asyncio.gather(
            *(prefetch_rank_checkpoint(*rank, shared_dir=str(checkpoint)) for rank in prepared)), 30)
        for rank, actor in enumerate(ranks):
            assert await actor.prefetched_files.remote() == [
                'adapter_config.json',
                f'optimizer_rank_{rank}.safetensors',
                f'optimizer_rank_{rank}.safetensors.json',
            ]
    finally:
        for actor in ranks:
            ray.kill(actor)

"""Exercise checkpoint staging, publication and peer training on one worker."""
import asyncio
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.server.task_queue.helpers import _DummyQueue
from twinkle.model.megatron.checkpoint_io import copy_rank_checkpoint, prefetch_rank_checkpoint
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.model.checkpoint import restore_checkpoint_weights, save_checkpoint_weights
from twinkle_server.task_queue.types import checkpoint_execution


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
    allow_stage = asyncio.Event()
    staging = asyncio.Event()
    sealed_path = asyncio.get_running_loop().create_future()
    write = asyncio.get_running_loop().create_future()
    events = []

    async def stage_server_checkpoint(name, output_dir):
        staging.set()
        await allow_stage.wait()
        sealed_path.set_result(Path(output_dir) / name)
        return [{'write': write}]

    async def call_backend(method, **kwargs):
        return await method(**kwargs)

    service = SimpleNamespace(model=SimpleNamespace(stage_server_checkpoint=stage_server_checkpoint),
                              call_backend=call_backend)

    async def save():
        uri, path = await manager.save_training(
            'training-a', 'same-step', partial(save_checkpoint_weights, service))
        return {'uri': uri, 'path': path}

    async def rollout_export():
        events.append('peer-export')
        checkpoint_execution.get().start_io()

    async def train():
        events.append('peer-step')

    async def follow_save():
        events.append('peer-save')
        checkpoint_execution.get().start_io()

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
async def test_slow_restore_allows_peer_training_before_apply(tmp_path):
    queue = _DummyQueue()
    queue.enable_compute_worker()
    read = asyncio.get_running_loop().create_future()
    io_started, peer_step = asyncio.Event(), asyncio.Event()
    restore_ids, events = [], []

    async def prefetch_server_checkpoint(*, checkpoint_dir, restore_id):
        assert checkpoint_dir == str(tmp_path.resolve())
        restore_ids.append(restore_id)
        io_started.set()
        return [{'read': read}]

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
        return await restore_checkpoint_weights(self=service, checkpoint_dir=tmp_path, resume=True,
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
async def test_ray_rank_local_checkpoint_transfer_uses_only_the_ranks_optimizer(tmp_path):
    import ray
    import tempfile

    @ray.remote
    class Rank:
        def stage(self, rank, target):
            scratch = tempfile.mkdtemp(prefix='checkpoint-test-')
            stage = Path(scratch) / 'step'
            stage.mkdir()
            (stage / f'optimizer_rank_{rank}.safetensors').write_text(str(rank))
            (stage / f'optimizer_rank_{rank}.safetensors.json').write_text(str(rank))
            if rank == 0:
                (stage / 'adapter_config.json').write_text('{}')
            return {'write': copy_rank_checkpoint(scratch, 'step', target)}

        def prefetch(self, rank, source, target):
            return {'read': prefetch_rank_checkpoint(source, target, f'optimizer_rank_{rank}.safetensors')}

    ranks = [Rank.remote(), Rank.remote()]
    try:
        receipts = await asyncio.gather(*(actor.stage.remote(rank, str(tmp_path)) for rank, actor in enumerate(ranks)))
        await asyncio.wait_for(asyncio.gather(*(receipt['write'] for receipt in receipts)), 30)
        checkpoint = tmp_path / 'step'
        assert len(list(checkpoint.iterdir())) == 5
        reads = await asyncio.gather(*(actor.prefetch.remote(rank, str(checkpoint), str(tmp_path / str(rank)))
                                       for rank, actor in enumerate(ranks)))
        await asyncio.wait_for(asyncio.gather(*(receipt['read'] for receipt in reads)), 30)
        for rank in range(2):
            assert sorted(path.name for path in (tmp_path / str(rank)).iterdir()) == [
                'adapter_config.json',
                f'optimizer_rank_{rank}.safetensors',
                f'optimizer_rank_{rank}.safetensors.json',
            ]
    finally:
        for actor in ranks:
            ray.kill(actor)

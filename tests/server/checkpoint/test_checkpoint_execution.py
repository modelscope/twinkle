"""Exercise checkpoint staging, publication and peer training on one worker."""
import asyncio
import errno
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
    queue.enable_compute_worker(stage_checkpoints=True)
    gate = BackendGate(enable_admission_gate=True)
    allow_stage = threading.Event()
    staging = asyncio.Event()
    loop = asyncio.get_running_loop()
    sealed_path = loop.create_future()
    write = loop.create_future()
    events = []

    def stage_server_checkpoint(name, checkpoint_kind, stage_id):
        loop.call_soon_threadsafe(staging.set)
        assert allow_stage.wait(5)
        return [('rank-node', 'local-dir')]

    def copy_rank(ranks, *, name, shared_dir):
        assert ranks == [('rank-node', 'local-dir')]
        sealed_path.set_result(Path(shared_dir) / name)
        return [write]

    monkeypatch.setattr('twinkle_server.model.checkpoint.copy_rank_checkpoints', copy_rank)

    service = SimpleNamespace(model=SimpleNamespace(stage_server_checkpoint=stage_server_checkpoint,
                                                  discard_staged_checkpoint=lambda **kwargs: None),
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
@pytest.mark.parametrize('with_optimizer', [True, False])
async def test_slow_restore_allows_peer_training_before_apply(tmp_path, monkeypatch, with_optimizer):
    queue = _DummyQueue()
    queue.enable_compute_worker(stage_checkpoints=True)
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

    monkeypatch.setattr('twinkle_server.model.checkpoint.prefetch_checkpoints', lambda *args, **kwargs: [read])

    async def restore_server_checkpoint(*, restore_id, resume, load_optimizer, adapter_name):
        assert restore_ids == [restore_id]
        assert resume and load_optimizer is with_optimizer and adapter_name == 'training-a'
        events.append('apply')
        return {'cur_step': 17}

    async def call_backend(method, *, fence_on_error=False, **kwargs):
        assert fence_on_error is (method is restore_server_checkpoint)
        return await method(**kwargs)

    async def fallback():
        pytest.fail('An owned Megatron restore must prefetch its checkpoint.')

    service = SimpleNamespace(
        model=SimpleNamespace(prefetch_server_checkpoint=prefetch_server_checkpoint,
                              restore_server_checkpoint=restore_server_checkpoint),
        call_backend=call_backend)

    async def restore():
        return await restore_checkpoint_weights(self=service, checkpoint_dir=source, resume=True,
                                                fallback=fallback, load_optimizer=with_optimizer, adapter_name='training-a')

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
async def test_weight_only_restore_can_read_shared_version_when_local_disk_is_full(tmp_path, monkeypatch):
    from ray.exceptions import RayTaskError

    source = tmp_path / 'step'
    source.mkdir()
    (source / 'weights').write_text('saved')
    async def prepare(method, **kwargs):
        return [('node', '/tmp/rank', 'optimizer_rank_0.safetensors')]

    def no_space(ranks, **kwargs):
        error = OSError(errno.ENOSPC, 'local disk full')
        raise RayTaskError('read', 'rank traceback', error).as_instanceof_cause()

    async def direct(*, fence_on_error):
        assert fence_on_error
        return (source / 'weights').read_text()

    service = SimpleNamespace(model=SimpleNamespace(prefetch_server_checkpoint=None), call_backend=prepare)
    monkeypatch.setattr('twinkle_server.model.checkpoint.prefetch_checkpoints', no_space)
    token = checkpoint_execution.set(CheckpointExecution('restore'))
    try:
        assert await restore_checkpoint_weights(service, checkpoint_dir=source, resume=False,
                                                fallback=direct, load_optimizer=False) == 'saved'
    finally:
        checkpoint_execution.reset(token)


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
        assert execution.backend_unsafe is apply_started
    finally:
        release.set()
        if peer is not None:
            await peer
        gate.shutdown()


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


@pytest.mark.asyncio
@pytest.mark.parametrize(('world_size', 'fail_stage', 'load_optimizer'), [(1, False, True), (2, False, True),
                                                                (2, False, False), (2, True, True)])
async def test_ray_rank_local_checkpoint_transfer_uses_only_the_ranks_optimizer(
    tmp_path, monkeypatch, world_size, fail_stage, load_optimizer,
):
    import ray

    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.infra.dispatch import _collect_func
    from twinkle_server.model.backends.checkpoint_io import copy_rank_checkpoints, prefetch_checkpoints
    from twinkle_server.model.backends.megatron_model import TwinkleCompatMegatronModel

    model = TwinkleCompatMegatronModel

    @ray.remote
    class Rank:
        def __init__(self, rank):
            self.rank = rank

        def save(self, name, output_dir):
            stage = Path(output_dir) / name
            optimizer = Path(self._rank_local_optimizer_path(stage))
            optimizer.write_text(str(self.rank))
            if getattr(self, "fail_next_save", False):
                self.fail_next_save = False
                self.failed_dir = output_dir
                raise OSError(errno.ENOSPC, "injected rank-stage failure")
            optimizer.with_suffix('.safetensors.json').write_text(str(self.rank))
            if self.rank == 0:
                (stage / 'adapter_config.json').write_text('{}')

        def _rank_local_optimizer_path(self, checkpoint_dir):
            return str(Path(checkpoint_dir) / f'optimizer_rank_{self.rank}.safetensors')

        checkpoint_optimizer_files = model.checkpoint_optimizer_files

        def stage(self, name, checkpoint_kind, stage_id):
            return model.stage_server_checkpoint.__wrapped__(self, name, checkpoint_kind, stage_id)

        def discard(self, checkpoint_kind, stage_id):
            model.discard_staged_checkpoint.__wrapped__(self, checkpoint_kind, stage_id)

        def fail_stage(self, prepared, name, checkpoint_kind, stage_id):
            assert Path(prepared[0][1]).is_dir()
            self.fail_next_save = True
            return self.stage(name, checkpoint_kind, stage_id)

        def failed_dir_exists(self):
            return Path(self.failed_dir).exists()

        def prefetch(self, source):
            return model.prefetch_server_checkpoint.__wrapped__(self, source, 'test-read')

        def prefetched_files(self):
            _, directory = self._server_checkpoint_read
            try:
                root = Path(directory.name)
                return sorted(path.name for path in root.iterdir()), (root / 'adapter_config.json').stat().st_ino
            finally:
                directory.cleanup()

    def collect(method, receipts):
        return RayHelper.do_get_and_collect_func(_collect_func, method._collect, receipts, None, timeout=30)()

    ranks = [Rank.remote(rank) for rank in range(world_size)]
    try:
        if fail_stage:
            manager = create_checkpoint_manager('review-token')
            monkeypatch.setattr(
                'twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
            manager.training_run_manager._write_info('run', {'base_model': 'test-model'})
            launch = []
            staged_dirs = []

            inject_failure = True

            async def call_backend(method, *, checkpoint_kind, stage_id, name=None):
                if method is model.discard_staged_checkpoint:
                    return await asyncio.gather(*(actor.discard.remote(checkpoint_kind, stage_id) for actor in ranks))
                prepared = ranks[0].stage.remote(name, checkpoint_kind, stage_id)
                staged_dirs.append(Path((await prepared)[0][1]))
                if inject_failure:
                    peer = ranks[1].fail_stage.remote(prepared, name, checkpoint_kind, stage_id)
                else:
                    peer = ranks[1].stage.remote(name, checkpoint_kind, stage_id)
                return await asyncio.to_thread(collect, model.stage_server_checkpoint, [prepared, peer])

            def copy_rank(*args, **kwargs):
                launch.append(args)
                return copy_rank_checkpoints(*args, **kwargs)

            monkeypatch.setattr('twinkle_server.model.checkpoint.copy_rank_checkpoints', copy_rank)
            service = SimpleNamespace(model=model, call_backend=call_backend)
            sampler_dir = Path((await ranks[0].stage.remote('live', 'sampler', 'live-id'))[0][1])
            await ranks[0].discard.remote('sampler', 'stale-id')
            token = checkpoint_execution.set(CheckpointExecution('training'))
            try:
                with pytest.raises(ray.exceptions.RayTaskError, match='injected rank-stage failure'):
                    await manager.save_training('run', 'step', partial(save_checkpoint_weights, service))
                assert launch == []
                assert not staged_dirs[0].exists()
                assert not await ranks[1].failed_dir_exists.remote()
                assert (sampler_dir / 'live' / 'adapter_config.json').is_file()
                assert not manager.get_ckpt_dir('run', 'weights/step').exists()
                assert not list(Path(manager.get_save_dir('run')).glob('.pending-*'))
                inject_failure = False
                _, saved = await manager.save_training('run', 'step', partial(save_checkpoint_weights, service))
                assert (Path(saved) / 'optimizer_rank_1.safetensors').read_text() == '1'
                assert not staged_dirs[-1].exists()
            finally:
                checkpoint_execution.reset(token)
                await ranks[0].discard.remote('sampler', 'live-id')
            return

        staged = await asyncio.to_thread(
            collect, model.stage_server_checkpoint,
            [actor.stage.remote('step', 'training', 'step-id') for actor in ranks])
        await asyncio.wait_for(asyncio.gather(
            *copy_rank_checkpoints(staged, name='step', shared_dir=str(tmp_path))), 30)
        checkpoint = tmp_path / 'step'
        assert len(list(checkpoint.iterdir())) == 1 + 2 * world_size
        if not load_optimizer:
            for path in checkpoint.glob('optimizer_rank_*'):
                path.unlink()
        prepared = await asyncio.to_thread(
            collect, model.prefetch_server_checkpoint, [actor.prefetch.remote(str(checkpoint)) for actor in ranks])
        await asyncio.wait_for(asyncio.gather(
            *prefetch_checkpoints(prepared, shared_dir=str(checkpoint), load_optimizer=load_optimizer)), 30)
        inodes = set()
        for rank, actor in enumerate(ranks):
            names, inode = await actor.prefetched_files.remote()
            expected = ['adapter_config.json']
            if load_optimizer:
                expected += [f'optimizer_rank_{rank}.safetensors', f'optimizer_rank_{rank}.safetensors.json']
            assert names == expected
            inodes.add(inode)
        assert len(inodes) == 1
    finally:
        for actor in ranks:
            ray.kill(actor)


@pytest.mark.parametrize('load_optimizer', [False, True])
def test_transformers_ranks_share_optimizer_and_stage_rank_rng(tmp_path, load_optimizer):
    from twinkle_server.model.backends.checkpoint_io import _prefetch_checkpoint
    from twinkle_server.model.backends.transformers_model import TwinkleCompatTransformersModel

    source = tmp_path / 'step'
    source.mkdir()
    for name in ('adapter_model.safetensors', 'optimizer.pt', 'rng_state_rank_0.pt', 'rng_state_rank_1.pt'):
        (source / name).write_text(name)
    model = object.__new__(TwinkleCompatTransformersModel)
    pattern, files = model.checkpoint_optimizer_files(source)
    ranks = [(tmp_path / str(rank), files) for rank in range(2)]
    _prefetch_checkpoint(source, ranks, pattern, load_optimizer)
    for path in source.iterdir():
        first, second = (root / path.name for root, _ in ranks)
        if path.name == 'optimizer.pt' and not load_optimizer:
            assert not first.exists() and not second.exists()
        else:
            assert first.read_text() == path.name and first.samefile(second)

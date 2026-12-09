# Copyright (c) ModelScope Contributors. All rights reserved.

"""Real filesystem save transactions shared by Tinker and Twinkle handlers."""
import asyncio
import os
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from twinkle_server.checkpoint.paths import TRAIN_RUN_INFO_FILENAME, _token_fingerprint, validate_ownership

from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.checkpoint.checkpoint_manager import hold_checkpoint_for_read
from twinkle_server.checkpoint import CheckpointManager, TrainingRunManager
from twinkle_server.exceptions import ResourceQuotaExceededError


@pytest.fixture
def manager(monkeypatch, tmp_path):
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = create_checkpoint_manager('test-token')
    manager.training_run_manager._write_info('run', {
        'training_run_id': 'run', 'model_owner': 'test-token', 'base_model': 'test-model', 'is_lora': True})
    return manager


def test_new_run_metadata_never_writes_raw_token(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from twinkle_server.checkpoint.training_run_manager import TrainingRunManager
    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    runs = TrainingRunManager('new-secret-token')
    config = SimpleNamespace(lora_config=None, base_model='model', user_metadata={}, save_dir=None)
    runs.save('run', config)
    metadata = (runs.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME).read_text()
    assert 'new-secret-token' not in metadata
    assert runs.get('run').model_owner == _token_fingerprint('new-secret-token')


def test_owner_fingerprint_replaces_legacy_raw_token_after_validation(manager):
    run = manager.training_run_manager.get_with_permission('run')
    assert run.model_owner == _token_fingerprint('test-token')
    metadata = (manager.training_run_manager.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME).read_text()
    assert 'test-token' not in metadata
    assert validate_ownership('test-token', run.model_owner)
    assert not validate_ownership('other-token', run.model_owner)


def test_list_runs_migrates_legacy_raw_owner(manager):
    run = manager.training_run_manager.list_runs().training_runs[0]
    assert run.model_owner == _token_fingerprint('test-token')
    metadata = (manager.training_run_manager.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME).read_text()
    assert manager.token not in metadata


def test_list_runs_keeps_pagination_order_during_legacy_owner_migration(manager):
    runs = manager.training_run_manager
    older = runs.get('run').model_dump(mode='json')
    runs._write_info('older', {**older, 'training_run_id': 'older'})
    for name, mtime in [('older', 1), ('run', 2)]:
        path = runs.get_model_dir(name) / TRAIN_RUN_INFO_FILENAME
        os.utime(path, (mtime, mtime))

    first = runs.list_runs(limit=1, offset=0).training_runs[0]
    second = runs.list_runs(limit=1, offset=1).training_runs[0]
    assert (first.training_run_id, second.training_run_id) == ('run', 'older')
    assert first.model_owner == second.model_owner == _token_fingerprint(manager.token)


def test_owner_fingerprint_lock_recheck_avoids_a_duplicate_write(manager, monkeypatch):
    training_runs = manager.training_run_manager
    legacy_run = training_runs.get('run')
    migrated_run = legacy_run.model_copy(update={'model_owner': _token_fingerprint('test-token')})
    monkeypatch.setattr(training_runs, 'get', lambda model_id: legacy_run)
    monkeypatch.setattr(training_runs, '_read_info', lambda model_id: migrated_run.model_dump(mode='json'))

    def unexpected_write(path, data):
        raise AssertionError('A concurrent migration must not be written twice')

    monkeypatch.setattr(training_runs, '_write_json_atomic', unexpected_write)
    assert training_runs.get_with_permission('run').model_owner == migrated_run.model_owner


def _writer(value, fail=False):
    async def save(name, output_dir):
        checkpoint = Path(output_dir) / name
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / 'weights').write_text(value)
        if fail:
            raise RuntimeError('injected save failure')
        return str(checkpoint)
    return save


@contextmanager
def _pause_first_commit(manager, monkeypatch):
    loop = asyncio.get_running_loop()
    committing = asyncio.Event()
    allow_commit = threading.Event()
    commit = manager.training_run_manager.set_last_checkpoint

    def pause(*args, **kwargs):
        if not committing.is_set():
            loop.call_soon_threadsafe(committing.set)
            assert allow_commit.wait(5)
        commit(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(manager.training_run_manager, 'set_last_checkpoint', pause)
        try:
            yield committing
        finally:
            allow_commit.set()


@pytest.mark.asyncio
async def test_storage_limit_serializes_commits_across_runs_and_counts_custom_roots(manager, monkeypatch, tmp_path):
    other_run = create_checkpoint_manager(manager.token)
    custom_root = tmp_path / 'custom-root'
    custom_root.mkdir()
    other_run.training_run_manager._write_info('custom', {'base_model': 'test-model', 'save_dir': str(custom_root)})
    await other_run.save_sampler('custom', 'existing', _writer('xx'))
    monkeypatch.setenv('TWINKLE_CHECKPOINT_STORAGE_LIMIT_BYTES', '10')
    results = await asyncio.gather(
        manager.save_training('run', 'one', _writer('x' * 6)),
        other_run.save_sampler('custom', 'two', _writer('x' * 6)),
        return_exceptions=True)
    assert sum(isinstance(result, ResourceQuotaExceededError) for result in results) == 1
    candidate, = (value for value in results if isinstance(value, tuple))
    selected = manager.parse_path(candidate[0])
    assert manager.get(selected.training_run_id, selected.checkpoint_id).size_bytes == 6
    assert manager.delete(selected.training_run_id, selected.checkpoint_id)
    assert manager.delete('custom', 'sampler_weights/existing')

    await manager.save_training('run', 'one', _writer('x' * 7))
    await other_run.save_sampler('custom', 'two', _writer('x' * 3))
    with pytest.raises(ResourceQuotaExceededError):
        await manager.save_training('run', 'one', _writer('x' * 8))
    assert manager.get('run', 'weights/one').size_bytes == 7
    await manager.save_training('run', 'one', _writer('small'))
    await other_run.save_sampler('custom', None, _writer('x' * 20))
    await manager.save_training('run', 'three', _writer('xx'))
    other_token = create_checkpoint_manager('other-token')
    await other_token.save_training('run', 'one', _writer('x' * 10))
    assert not list(Path(manager.get_save_dir('run')).glob('.pending-*'))


@pytest.mark.asyncio
async def test_quota_recount_survives_live_retirement_and_ignores_old_usage(manager, monkeypatch):
    await manager.save_training('run', 'history', _writer('x' * 7))
    live, live_path = await manager.save_sampler('run', None, _writer('x' * 20))
    new_live_path = Path(live_path)
    old_usage = manager.training_run_manager.get_base_dir() / '.checkpoint-usage.json'
    old_usage.write_text('{}')
    monkeypatch.setenv('TWINKLE_CHECKPOINT_STORAGE_LIMIT_BYTES', '10')
    enumerated = threading.Event()
    retired = threading.Event()
    read_record = manager._read_checkpoint_record

    def read_after_retirement(path, *, strict=False):
        if strict and path == new_live_path:
            enumerated.set()
            assert retired.wait(5)
        return read_record(path, strict=strict)

    monkeypatch.setattr(manager, '_read_checkpoint_record', read_after_retirement)
    save = asyncio.create_task(manager.save_training('run', 'fits', _writer('x' * 3)))
    try:
        assert await asyncio.to_thread(enumerated.wait, 5)
        next_live, _ = await manager.save_sampler('run', None, _writer('x' * 20))
        assert next_live != live and not new_live_path.is_symlink()
    finally:
        retired.set()
        await save

    with pytest.raises(ResourceQuotaExceededError):
        await manager.save_training('run', 'over', _writer('x'))

    def fail_commit(*args, **kwargs):
        raise OSError('injected commit failure')

    with monkeypatch.context() as patch:
        patch.setattr(manager.training_run_manager, 'set_last_checkpoint', fail_commit)
        with pytest.raises(OSError, match='injected commit failure'):
            await manager.save_training('run', 'history', _writer('x'))
    assert manager.get('run', 'weights/history').size_bytes == 7
    with pytest.raises(ResourceQuotaExceededError):
        await manager.save_training('run', 'over', _writer('x'))

    assert manager.delete('run', 'weights/history')
    await manager.save_training('run', 'fits', _writer('x' * 10))


@pytest.mark.asyncio
async def test_named_and_live_versions_have_separate_lifetimes(manager):
    first, first_dir = await manager.save_sampler('run', 'x', _writer('x'))
    second, _ = await manager.save_sampler('run', 'y', _writer('y'))
    live, _ = await manager.save_sampler('run', None, _writer('live-1'))
    latest, _ = await manager.save_sampler('run', None, _writer('live-2'))
    assert first.endswith('/x') and second.endswith('/y')
    assert Path(first_dir, 'weights').read_text() == 'x'
    assert manager.resolve_load_path(first).checkpoint_name == 'x'
    assert manager.get('run', manager.parse_path(live).checkpoint_id) is None
    assert manager.get('run', manager.parse_path(latest).checkpoint_id) is not None
    listed = manager.list_checkpoints('run').checkpoints
    assert {ckpt.checkpoint_id for ckpt in listed} == {
        'sampler_weights/x', 'sampler_weights/y', manager.parse_path(latest).checkpoint_id}
    assert all(ckpt.size_bytes > 0 for ckpt in listed)
    assert 'last_checkpoint' not in manager.training_run_manager._read_info('run')
    assert manager.delete('run', manager.parse_path(latest).checkpoint_id)
    assert Path(first_dir).exists()
    assert manager.delete('run', 'sampler_weights/x')
    assert not Path(first_dir).exists()


@pytest.mark.asyncio
async def test_overwrite_keeps_uri_but_changes_backend_path(manager):
    uri, directory = await manager.save_sampler('run', 'x', _writer('first'))
    previous = Path(manager.parse_adapter_uri(uri)[1])
    after_uri, after_dir = await manager.save_sampler('run', 'x', _writer('second'))
    assert (after_uri, after_dir) == (uri, directory)
    assert Path(directory, 'weights').read_text() == 'second'
    current = Path(manager.parse_adapter_uri(uri)[1])
    assert current != previous and current.is_dir()
    assert not previous.exists()
    assert not list(Path(directory).parent.glob('.pending-*'))


@pytest.mark.asyncio
async def test_same_model_saves_are_serialized(manager):
    active = 0
    max_active = 0
    async def save(name, output_dir):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        await _writer('same')(name, output_dir)
        active -= 1
    other = create_checkpoint_manager(manager.token)
    results = await asyncio.gather(*(owner.save_sampler('run', 'x', save) for owner in (manager, other, manager)))
    assert max_active == 1
    assert len(set(results)) == 1


@pytest.mark.asyncio
async def test_cancelling_lock_waiter_does_not_block_following_saves(manager, monkeypatch):
    import twinkle_server.checkpoint.checkpoint_manager as module
    loop = asyncio.get_running_loop()
    started, finish, waiting_for_lock = asyncio.Event(), asyncio.Event(), asyncio.Event()
    acquire = module.acquire_lock

    def observe_acquire(lock, blocking=False):
        acquired = acquire(lock, blocking=blocking)
        if not acquired:
            loop.call_soon_threadsafe(waiting_for_lock.set)
        return acquired

    monkeypatch.setattr(module, 'acquire_lock', observe_acquire)

    async def held_save(name, output_dir):
        started.set()
        await finish.wait()
        return await _writer('first')(name, output_dir)

    first = asyncio.create_task(manager.save_sampler('run', 'x', held_save))
    await started.wait()
    waiting = asyncio.create_task(manager.save_sampler('run', 'x', _writer('cancelled')))
    try:
        await asyncio.wait_for(waiting_for_lock.wait(), timeout=2)
        assert not waiting.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        finish.set()
        await first
    uri, directory = await manager.save_sampler('run', 'x', _writer('last'))
    assert uri.endswith('/x') and Path(directory, 'weights').read_text() == 'last'


@pytest.mark.parametrize('name', ['x', None])
@pytest.mark.parametrize('failure', ['backend', 'write', 'flush', 'replace'])
@pytest.mark.asyncio
async def test_save_failure_preserves_run_and_checkpoint(manager, monkeypatch, name, failure):
    import twinkle_server.checkpoint.training_run_manager as run_module
    runs = manager.training_run_manager
    old_uri, directory = await manager.save_sampler('run', name, _writer('first'))
    info_path = runs.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME
    before = info_path.read_bytes()
    before_checkpoint = Path(directory, 'checkpoint_metadata.json').read_bytes()
    versions = set(Path(directory).parent.joinpath('.versions').iterdir())
    replace = run_module.os.replace

    def fail(*args, **kwargs):
        if failure == 'replace' and Path(args[1]) != info_path:
            return replace(*args, **kwargs)
        if failure == 'write':
            stream = args[1]
            stream.write('{')
            stream.flush()
        raise OSError('injected metadata failure')

    if failure != 'backend':
        target, attr = {'write': (run_module.json, 'dump'), 'flush': (run_module.os, 'fsync'),
                        'replace': (run_module.os, 'replace')}[failure]
        monkeypatch.setattr(target, attr, fail)
    with pytest.raises((OSError, RuntimeError), match='injected'):
        await manager.save_sampler('run', name, _writer('second', fail=failure == 'backend'))
    assert Path(directory, 'weights').read_text() == 'first'
    assert Path(directory, 'checkpoint_metadata.json').read_bytes() == before_checkpoint
    assert info_path.read_bytes() == before
    assert manager.resolve_load_path(old_uri).checkpoint_name == old_uri.rsplit('/', 1)[1]
    assert not list(info_path.parent.glob(f'.{info_path.name}-*'))
    assert not list(Path(directory).parent.glob('.pending-*'))
    assert set(Path(directory).parent.joinpath('.versions').iterdir()) == versions


@pytest.mark.asyncio
async def test_publish_failure_preserves_existing_version(manager, monkeypatch):
    uri, directory = await manager.save_sampler('run', 'x', _writer('first'))
    previous = manager.parse_adapter_uri(uri)[1]
    versions = Path(directory).parent / '.versions'
    before = set(versions.iterdir())
    replace = Path.replace

    def fail(path, target):
        if path.name == '.new':
            raise OSError('injected publish failure')
        return replace(path, target)

    monkeypatch.setattr(Path, 'replace', fail)
    with pytest.raises(OSError, match='publish failure'):
        await manager.save_sampler('run', 'x', _writer('second'))
    assert manager.parse_adapter_uri(uri)[1] == previous
    assert Path(directory, 'weights').read_text() == 'first'
    assert set(versions.iterdir()) == before
    assert not list(Path(directory).parent.glob('.pending-*'))


@pytest.mark.parametrize('name', ['x', None])
@pytest.mark.asyncio
async def test_cancelling_active_save_keeps_previous_checkpoint(manager, name):
    uri, directory = await manager.save_sampler('run', name, _writer('first'))
    runs = manager.training_run_manager
    info_path = runs.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME
    before = info_path.read_bytes()
    started = asyncio.Event()

    async def partial_save(name, output_dir):
        checkpoint = Path(output_dir) / name
        checkpoint.mkdir()
        (checkpoint / 'weights').write_text('unfinished')
        started.set()
        await asyncio.Event().wait()

    pending = asyncio.create_task(manager.save_sampler('run', name, partial_save))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert Path(manager.parse_adapter_uri(uri)[1], 'weights').read_text() == 'first'
    assert info_path.read_bytes() == before
    assert not list(Path(directory).parent.glob('.pending-*'))

    # Cancellation must also release the shared lock for the next save.
    _, current = await asyncio.wait_for(manager.save_sampler('run', name, _writer('next')), timeout=2)
    assert Path(current, 'weights').read_text() == 'next'


@pytest.mark.asyncio
async def test_save_preserves_unmanaged_directory(manager):
    from unittest.mock import AsyncMock
    from twinkle_server.exceptions import RequestRejectedError

    directory = Path(manager.get_save_dir('run', is_sampler=True)) / 'x'
    directory.mkdir(parents=True)
    (directory / 'weights').write_text('unmanaged')
    backend = AsyncMock()
    with pytest.raises(RequestRejectedError, match='unmanaged path'):
        await manager.save_sampler('run', 'x', backend)
    backend.assert_not_awaited()
    assert (directory / 'weights').read_text() == 'unmanaged'
    assert not manager.delete('run', f'sampler_weights/{directory.name}')
    assert not list(directory.parent.joinpath('.versions').iterdir())


@pytest.mark.parametrize('name', ['x', None])
@pytest.mark.asyncio
async def test_failed_first_save_does_not_publish_checkpoint(manager, monkeypatch, name):
    runs = manager.training_run_manager
    info_path = runs.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME
    before = info_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError('injected metadata failure')

    monkeypatch.setattr(runs, 'set_last_checkpoint', fail)
    with pytest.raises(OSError, match='metadata failure'):
        await manager.save_sampler('run', name, _writer('uncommitted'))
    save_dir = Path(manager.get_save_dir('run', is_sampler=True))
    assert info_path.read_bytes() == before
    assert not manager.list_checkpoints('run').checkpoints
    assert not list(save_dir.glob('.pending-*'))
    assert not list(save_dir.joinpath('.versions').iterdir())
    assert not any(path.is_symlink() for path in save_dir.iterdir())


@pytest.mark.asyncio
async def test_missing_backend_weights_does_not_publish_checkpoint(manager):
    runs = manager.training_run_manager
    info_path = runs.get_model_dir('run') / TRAIN_RUN_INFO_FILENAME
    before = info_path.read_bytes()

    async def save_without_weights(*, name, output_dir):
        return str(Path(output_dir) / name)

    with pytest.raises(RuntimeError, match='did not materialize'):
        await manager.save_sampler('run', 'x', save_without_weights)
    assert info_path.read_bytes() == before
    assert not manager.list_checkpoints('run').checkpoints
    assert not list(Path(manager.get_save_dir('run', is_sampler=True)).glob('.pending-*'))


@pytest.mark.asyncio
async def test_checkpoint_staging_does_not_block_replica_health(manager, monkeypatch):
    from twinkle_server.checkpoint import checkpoint_manager as storage

    loop = asyncio.get_running_loop()
    probe_answered = threading.Event()
    make_files = storage._CheckpointFiles

    def slow_staging(*args):
        loop.call_soon_threadsafe(probe_answered.set)
        assert probe_answered.wait(1), 'Checkpoint staging blocked the replica event loop'
        return make_files(*args)

    monkeypatch.setattr(storage, '_CheckpointFiles', slow_staging)
    _, directory = await manager.save_training('run', 'step', _writer('weights'))
    assert Path(directory, 'weights').read_text() == 'weights'


@pytest.mark.asyncio
@pytest.mark.parametrize('save_method', ['save_training', 'save_sampler'])
async def test_checkpoint_metadata_does_not_block_replica_health(manager, monkeypatch, save_method):
    loop = asyncio.get_running_loop()
    probe_answered = threading.Event()
    write_metadata = manager.training_run_manager.set_last_checkpoint

    def slow_metadata(*args, **kwargs):
        loop.call_soon_threadsafe(probe_answered.set)
        assert probe_answered.wait(1), 'Checkpoint metadata blocked the replica event loop'
        write_metadata(*args, **kwargs)

    monkeypatch.setattr(manager.training_run_manager, 'set_last_checkpoint', slow_metadata)
    uri, _ = await getattr(manager, save_method)('run', 'step', _writer('weights'))
    assert manager.get('run', manager.parse_path(uri).checkpoint_id).size_bytes > 0


@pytest.mark.asyncio
async def test_cancel_during_sampler_commit_keeps_staging_and_lock_until_commit_finishes(manager, monkeypatch):
    save_dir = Path(manager.get_save_dir('run', is_sampler=True))

    with _pause_first_commit(manager, monkeypatch) as committing:
        first = asyncio.create_task(manager.save_sampler('run', 'x', _writer('first')))
        await asyncio.wait_for(committing.wait(), 2)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        assert list(save_dir.glob('.pending-*'))
        second = asyncio.create_task(manager.save_sampler('run', 'x', _writer('second')))
        await asyncio.sleep(0)
        assert (save_dir / 'x' / 'weights').read_text() == 'first'
        assert not second.done()
    with pytest.raises(asyncio.CancelledError):
        await first
    _, directory = await asyncio.wait_for(second, 5)
    assert Path(directory, 'weights').read_text() == 'second'
    assert not list(save_dir.glob('.pending-*'))


@pytest.mark.asyncio
@pytest.mark.parametrize(('save_method', 'pointer'), [
    ('save_training', 'last_checkpoint'), ('save_sampler', 'last_sampler_checkpoint')])
async def test_checkpoint_timeout_cannot_finish_before_commit(manager, monkeypatch, save_method, pointer):
    deadline = asyncio.timeout(None)

    async def save_with_timeout():
        async with deadline:
            return await getattr(manager, save_method)('run', 'step', _writer('weights'))

    with _pause_first_commit(manager, monkeypatch) as committing:
        save = asyncio.create_task(save_with_timeout())
        await asyncio.wait_for(committing.wait(), 2)
        deadline.reschedule(asyncio.get_running_loop().time())
        await asyncio.sleep(0)
        assert deadline.expired()
        assert not save.done()
        assert pointer not in manager.training_run_manager._read_info('run')
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(save, 2)
    assert manager.training_run_manager._read_info('run')[pointer]['checkpoint_id'].endswith('/step')


@pytest.mark.asyncio
@pytest.mark.parametrize('dialect', ['tinker', 'twinkle'])
async def test_training_and_sampler_checkpoints_share_storage(manager, dialect):
    from tinker.types import CreateModelRequest as TinkerCreate
    from twinkle.protocol.types.training import CreateModelRequest as TwinkleCreate

    config = dict(base_model='test-model', lora_config={'rank': 8, 'train_mlp': True}, user_metadata={'owner': 'a'})
    if dialect == 'tinker':
        request = TinkerCreate(session_id='session', model_seq_id=1, **config)
    else:
        request = TwinkleCreate(**config)
    manager.training_run_manager.save('run', request)
    training_uri, training_dir = await manager.save_training('run', 'step', _writer('training'))
    sampler_uri, sampler_dir = await manager.save_sampler('run', 'sample', _writer('sampler'))
    peer = create_checkpoint_manager(manager.token)

    assert peer.resolve_load_path(training_uri).checkpoint_name == 'step'
    assert peer.resolve_checkpoint_dir(training_uri) == training_dir
    assert peer.resolve_checkpoint_dir(sampler_uri) == sampler_dir
    assert peer.get_weights_info(training_uri)['base_model'] == 'test-model'
    assert {ckpt.checkpoint_id for ckpt in peer.list_checkpoints('run').checkpoints} == {
        'weights/step', 'sampler_weights/sample'}
    assert peer.get('run', 'weights/step').size_bytes > 0
    run = peer.training_run_manager.get('run').model_dump(mode='json')
    assert run['last_checkpoint']['checkpoint_id'] == 'weights/step'
    assert run['last_sampler_checkpoint']['checkpoint_id'] == 'sampler_weights/sample'

    # Deleting through either SDK must preserve the same on-disk record and response fields.
    await manager.save_training('run', 'second', _writer('second'))
    assert peer.delete('run', 'weights/second')
    stored = peer.training_run_manager._read_info('run')['last_checkpoint']
    assert stored == manager._read_ckpt_info('run', 'weights/step')
    assert stored['twinkle_path'] == training_uri and 'tinker_path' not in stored
    assert stored['train_mlp'] and stored['lora_rank'] == 8 and stored['user_metadata'] == {'owner': 'a'}
    for reader in (manager, peer):
        assert reader.training_run_manager.get('run').last_checkpoint['twinkle_path'] == training_uri
        assert reader.get('run', 'weights/step').twinkle_path == training_uri
    version = Path(training_dir).resolve(strict=True)
    assert peer.delete('run', 'weights/step')
    info = manager.training_run_manager._read_info('run')
    assert info['last_checkpoint'] is None
    assert info['last_sampler_checkpoint']['checkpoint_id'] == 'sampler_weights/sample'
    assert not Path(training_dir).exists()
    assert not version.exists()
    assert Path(sampler_dir, 'weights').read_text() == 'sampler'
    assert not peer.delete('run', 'weights/step')
    assert peer.delete('run', 'sampler_weights/sample')
    assert manager.training_run_manager._read_info('run')['last_sampler_checkpoint'] is None


@pytest.mark.asyncio
async def test_restore_source_survives_until_reader_finishes(manager, monkeypatch):
    from twinkle_server.checkpoint import checkpoint_manager as storage

    _, public_path = await manager.save_training('run', 'step', _writer('old'))
    loop = asyncio.get_running_loop()
    blocked = asyncio.Event()
    acquire = storage.acquire_lock

    def observe_lock(lock, blocking):
        acquired = acquire(lock, blocking)
        if not acquired:
            loop.call_soon_threadsafe(blocked.set)
        return acquired

    monkeypatch.setattr(storage, 'acquire_lock', observe_lock)
    async with hold_checkpoint_for_read(public_path) as version:
        overwrite = asyncio.create_task(manager.save_training('run', 'step', _writer('new')))
        await asyncio.wait_for(blocked.wait(), 2)
        assert (version / 'weights').read_text() == 'old'
        assert not overwrite.done()
    await asyncio.wait_for(overwrite, 2)
    assert not version.exists()
    assert (Path(public_path) / 'weights').read_text() == 'new'


@pytest.mark.asyncio
async def test_load_and_resume_use_public_directory_while_sampler_cache_uses_version(manager):
    uri, public_directory = await manager.save_sampler('run', 'sample', _writer('sampler'))
    assert manager.sampling_training_id(uri) == 'run'
    assert manager.sampling_training_id('/mnt/external/checkpoint') is None
    load = manager.resolve_load_path(uri)
    assert Path(load.checkpoint_dir, load.checkpoint_name) == Path(public_directory)
    assert manager.resolve_checkpoint_dir(uri) == public_directory
    physical_directory = Path(manager.parse_adapter_uri(uri)[1])
    assert physical_directory == Path(public_directory).resolve()
    assert physical_directory != Path(public_directory)

    other = type(manager)('another-token', type(manager.training_run_manager)('another-token'))
    assert other.sampling_training_id(uri) is None
    with pytest.raises(ValueError, match='not found or access denied'):
        other.resolve_checkpoint_dir(uri)


@pytest.mark.parametrize('path', ['/external/checkpoint', './relative/checkpoint'])
def test_external_load_paths_are_preserved(manager, path):
    load = manager.resolve_load_path(path)
    assert load.checkpoint_name == path and load.checkpoint_dir is None
    assert load.managed_directory is None
    assert manager.resolve_checkpoint_dir(path) == path


def test_weights_metadata_routes_only_external_models_to_hub(manager, monkeypatch):
    from unittest.mock import Mock

    hub = Mock(return_value={'base_model': 'test-model'})
    monkeypatch.setattr(manager, '_get_weights_info_from_hub', hub)
    for path in ('twinkle://malformed', 'twinkle://missing/weights/step', 's3://bucket/step', 'oss://bucket/step'):
        assert manager.get_weights_info(path) is None
        with pytest.raises(ValueError):
            manager.resolve_load_path(path)
    assert manager.get_weights_info('org/model') == hub.return_value
    hub.assert_called_once_with('org/model')


@pytest.mark.asyncio
async def test_overwrite_invalidates_existing_vllm_path_cache(manager):
    """Exercise the real cache method with file-backed adapter loading, not GPU generation."""
    from types import SimpleNamespace
    from twinkle.sampler.vllm_sampler.vllm_engine import VLLMEngine
    engine = VLLMEngine.__new__(VLLMEngine)
    engine._lora_request_cache = {}
    engine._lora_load_tasks = {}
    loaded = []

    async def load(path):
        request = SimpleNamespace(weights=Path(path, 'weights').read_text())
        loaded.append(request)
        return request

    engine._load_lora = load
    uri, _ = await manager.save_sampler('run', 'x', _writer('first'))

    async def cached_adapter():
        return await engine._get_or_load_lora(manager.parse_adapter_uri(uri)[1])

    first = await cached_adapter()
    assert await cached_adapter() is first
    after, _ = await manager.save_sampler('run', 'x', _writer('second'))
    assert after == uri
    second = await cached_adapter()
    assert first.weights == 'first' and second.weights == 'second'
    assert await cached_adapter() is second and len(loaded) == 2


@pytest.mark.asyncio
async def test_live_uri_cannot_be_rebound_even_when_retirement_fails(manager, monkeypatch):
    from twinkle_server.checkpoint import checkpoint_manager as storage
    from twinkle_server.exceptions import RequestRejectedError

    live, public = await manager.save_sampler('run', None, _writer('first'))
    previous = Path(public).resolve(strict=True)
    with pytest.raises(RequestRejectedError, match='reserved'):
        await manager.save_sampler('run', Path(public).name, _writer('named'))
    named, named_path = await manager.save_sampler('run', 'live_named', _writer('named'))

    retire_version = storage.retire_version
    with monkeypatch.context() as fault:
        def fail_oldest_retirement(version):
            if version == previous:
                raise OSError('injected reclaim failure')
            retire_version(version)
        fault.setattr(storage, 'retire_version', fail_oldest_retirement)
        new_uri, new_public = await manager.save_sampler('run', None, _writer('second'))
        assert new_uri != live and Path(new_public, 'weights').read_text() == 'second'
        newest, _ = await manager.save_sampler('run', None, _writer('third'))

    for old in (live, new_uri):
        with pytest.raises(RequestRejectedError, match='does not exist'):
            async with manager.hold_adapter_uri(old):
                pytest.fail('the old URI remained published')
    async with manager.hold_adapter_uri(newest) as (current, _):
        assert Path(current, 'weights').read_text() == 'third'
    assert (previous / 'weights').read_text() == 'first'
    await manager.save_sampler('run', None, _writer('fourth'))
    assert not previous.exists()
    assert manager.resolve_checkpoint_dir(named) == named_path
    assert Path(named_path, 'weights').read_text() == 'named'


@pytest.mark.asyncio
async def test_sampler_update_does_not_rewrite_existing_save_dir_pointer(monkeypatch, tmp_path):
    import twinkle_server.checkpoint.training_run_manager as run_module
    monkeypatch.setattr(run_module, 'TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path / 'default'))
    runs = TrainingRunManager('test-token')
    (tmp_path / 'external').mkdir()
    runs._write_info('run', {'base_model': 'test-model', 'save_dir': str(tmp_path / 'external')})
    pointer = runs._default_model_dir('run') / TRAIN_RUN_INFO_FILENAME
    original = pointer.read_bytes()
    write_atomic = runs._write_json_atomic

    def write(path, data):
        if path == pointer:
            raise PermissionError('Existing pointer is now read-only')
        return write_atomic(path, data)

    monkeypatch.setattr(runs, '_write_json_atomic', write)
    manager = CheckpointManager('test-token', runs)
    uri, directory = await manager.save_sampler('run', 'x', _writer('first'))
    assert pointer.read_bytes() == original
    assert Path(directory, 'weights').read_text() == 'first'
    assert runs._read_info('run')['last_sampler_checkpoint']['twinkle_path'] == uri


@pytest.mark.asyncio
async def test_reserved_sampler_name_is_rejected_before_backend_or_file_io(manager):
    from unittest.mock import AsyncMock
    from twinkle_server.exceptions import RequestRejectedError
    save = AsyncMock()
    with pytest.raises(RequestRejectedError, match='reserved'):
        await manager.save_sampler('run', 'latest', save)
    save.assert_not_awaited()
    assert not Path(manager.get_save_dir('run', is_sampler=True)).exists()


@pytest.mark.asyncio
async def test_delete_rejects_non_checkpoint_paths(manager):
    """Only a concrete checkpoint may be deleted, never a kind root, alias, or the run root."""
    await manager.save_training('run', 'step', _writer('training'))
    await manager.save_sampler('run', None, _writer('live'))
    run_dir = manager.training_run_manager.get_model_dir('run')

    def snapshot():
        return sorted(path.relative_to(run_dir).as_posix() for path in run_dir.rglob('*'))

    before = snapshot()
    for checkpoint_id in ('weights', 'sampler_weights', '.', 'sampler_weights/latest', 'weights/../weights/step'):
        assert manager.delete('run', checkpoint_id) is False, checkpoint_id
    assert snapshot() == before
    assert manager.delete('run', 'weights/step') is True
    assert not (run_dir / 'weights/step').exists()


@pytest.mark.asyncio
async def test_delete_missing_ok_requires_an_owned_run_and_an_absent_path(manager):
    from twinkle_server.exceptions import ResourceNotFoundError
    from twinkle_server.gateway.use_cases import delete_checkpoint

    run_id = 'run'
    await manager.save_sampler(run_id, 'saved', _writer('sample'))
    key = 'sampler_weights/saved'

    with pytest.raises(ResourceNotFoundError, match='access denied'):
        delete_checkpoint('other-token', run_id, key, missing_ok=True)
    assert manager.get(run_id, key) is not None

    assert delete_checkpoint('test-token', run_id, key, missing_ok=True)
    assert delete_checkpoint('test-token', run_id, key, missing_ok=True)
    assert not delete_checkpoint('test-token', run_id, key)

    manager.get_ckpt_dir(run_id, key).mkdir()
    assert not delete_checkpoint('test-token', run_id, key, missing_ok=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('replace', [False, True])
async def test_delete_retry_recovers_version_after_public_link_and_metadata_are_gone(manager, monkeypatch, replace):
    import twinkle_server.checkpoint.checkpoint_manager as storage
    from twinkle_server.gateway.use_cases import delete_checkpoint

    await manager.save_sampler('run', 'saved', _writer('sample'))
    key = 'sampler_weights/saved'
    public_path = manager.get_ckpt_dir('run', key)
    version = public_path.resolve()
    original_rmtree = storage.shutil.rmtree

    def partially_delete(path, *args, **kwargs):
        if path == version:
            (version / storage.CHECKPOINT_INFO_FILENAME).unlink()
            raise OSError('injected partial version deletion')
        return original_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage.shutil, 'rmtree', partially_delete)
        with pytest.raises(OSError, match='partial version deletion'):
            delete_checkpoint('test-token', 'run', key, missing_ok=True)
    assert not public_path.is_symlink()
    assert (version / 'weights').is_file()
    if replace:
        await manager.save_sampler('run', 'saved', _writer('replacement'))

    assert delete_checkpoint('test-token', 'run', key, missing_ok=True)
    assert not version.exists()
    assert not list(public_path.parent.glob('.deleting-*'))
    last = manager.training_run_manager.get('run').last_sampler_checkpoint
    if replace:
        assert (public_path / 'weights').read_text() == 'replacement'
        assert last['checkpoint_id'] == key
    else:
        assert last is None


@pytest.mark.asyncio
async def test_sampler_rejects_incomplete_managed_uri(manager):
    from twinkle_server.exceptions import RequestRejectedError

    with pytest.raises(RequestRejectedError, match='Invalid checkpoint URI'):
        async with manager.hold_adapter_uri('twinkle://my-adapter'):
            pytest.fail('An incomplete service URI must not reach the sampler')

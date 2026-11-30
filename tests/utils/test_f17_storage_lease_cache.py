# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 12-F-3 (WriteLease) and 12-F-4 (read-cache key includes the endpoint).

Kills: 12-F-3 -- a seal used to hold a plain barrier a failed rank never reached, and an abort
could delete the shared target. Reverse: restore the bare barrier / target deletion and the
cross-rank raise or the target-survival assertion goes red.
Kills: 12-F-4 -- the cache key used to hash only the bucket path, so two endpoints shared one
cache. Reverse: drop the endpoint from the key and the two-endpoint divergence assertion goes red.
"""
import hashlib
import json
import os
import shutil
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from twinkle.utils.storage import LocalDiskStorage, S3Storage, Storage, WriteLease


class _CopyStorage(Storage):
    """Remote-storage stand-in whose 'upload' copies into a local target directory.

    The transport is replaced (no object store in a CPU test); the lease semantics under test
    (flush -> outcome exchange -> markers last -> cleanup) run unchanged.
    """

    remote = True

    def __init__(self, fail_flush=False):
        self.fail_flush = fail_flush
        self.uploads = []

    def _upload_lease(self, lease, *, markers):
        if self.fail_flush and not markers:
            raise OSError('disk full while flushing files')
        os.makedirs(lease.target, exist_ok=True)
        for root, _, files in os.walk(lease.path):
            for name in files:
                local = os.path.join(root, name)
                rel = os.path.relpath(local, lease.path)
                if (rel in lease.markers) != markers:
                    continue
                shutil.copyfile(local, os.path.join(lease.target, rel))
                self.uploads.append((rel, markers))


def _lease(tmp_path, storage, markers=('DONE',)):
    staging = tempfile.mkdtemp(prefix='f17-lease-', dir=str(tmp_path))
    target = str(tmp_path / 'shared-target')
    return WriteLease(staging, target, markers=markers, storage=storage)


def test_local_seal_success_runs_rotation(tmp_path):
    lease = _lease(tmp_path, LocalDiskStorage())
    calls = []
    lease.rotate = lambda: calls.append('rotated')
    lease.seal(None)
    assert calls == ['rotated']


def test_local_seal_failure_raises_and_skips_rotation(tmp_path):
    lease = _lease(tmp_path, LocalDiskStorage())
    calls = []
    lease.rotate = lambda: calls.append('rotated')
    with pytest.raises(RuntimeError, match='write failed'):
        lease.seal(RuntimeError('write failed'))
    assert calls == []


def test_remote_commit_uploads_files_then_markers_and_discards_staging(tmp_path):
    storage = _CopyStorage()
    lease = _lease(tmp_path, storage)
    with open(os.path.join(lease.path, 'weights.bin'), 'w') as f:
        f.write('w')
    with open(os.path.join(lease.path, 'DONE'), 'w') as f:
        f.write('m')
    lease.commit()
    assert storage.uploads == [('weights.bin', False), ('DONE', True)]
    assert os.path.isfile(os.path.join(lease.target, 'weights.bin'))
    assert os.path.isfile(os.path.join(lease.target, 'DONE'))
    assert not os.path.exists(lease.path)


def test_remote_flush_failure_never_seals_markers_and_keeps_target(tmp_path):
    storage = _CopyStorage(fail_flush=True)
    lease = _lease(tmp_path, storage)
    os.makedirs(lease.target, exist_ok=True)
    with open(os.path.join(lease.target, 'preexisting.bin'), 'w') as f:
        f.write('old')
    with open(os.path.join(lease.path, 'weights.bin'), 'w') as f:
        f.write('w')
    with open(os.path.join(lease.path, 'DONE'), 'w') as f:
        f.write('m')
    with pytest.raises(OSError, match='disk full'):
        lease.commit()
    assert not os.path.exists(os.path.join(lease.target, 'DONE'))
    assert os.path.isfile(os.path.join(lease.target, 'preexisting.bin'))
    assert not os.path.exists(lease.path)  # abort drops only this rank's staging


def test_abort_drops_staging_only(tmp_path):
    storage = _CopyStorage()
    lease = _lease(tmp_path, storage)
    os.makedirs(lease.target, exist_ok=True)
    with open(os.path.join(lease.target, 'shared.bin'), 'w') as f:
        f.write('shared')
    with open(os.path.join(lease.path, 'staged.bin'), 'w') as f:
        f.write('staged')
    lease.abort()
    assert not os.path.exists(lease.path)
    assert os.path.isfile(os.path.join(lease.target, 'shared.bin'))


def _seal_worker(rank, world, init_file, target, out_dir):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29517'
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world)
    try:
        storage = _CopyStorage()
        staging = tempfile.mkdtemp(prefix=f'f17-rank{rank}-')
        lease = WriteLease(staging, target, markers=('DONE',), storage=storage)
        with open(os.path.join(staging, f'rank{rank}.bin'), 'w') as f:
            f.write('w')
        with open(os.path.join(staging, 'DONE'), 'w') as f:
            f.write('m')
        error = RuntimeError('rank0 write failed') if rank == 0 else None
        outcome = {'raised': None, 'uploads': storage.uploads}
        try:
            lease.seal(error)
        except BaseException as e:
            outcome['raised'] = f'{type(e).__name__}: {e}'
        outcome['target_exists'] = os.path.isdir(target)
        outcome['marker_uploaded'] = os.path.exists(os.path.join(target, 'DONE'))
        with open(os.path.join(out_dir, f'rank{rank}.json'), 'w') as f:
            json.dump(outcome, f)
    finally:
        dist.destroy_process_group()


def test_any_rank_failure_raises_on_every_rank_and_keeps_the_shared_target(tmp_path):
    init_file = str(tmp_path / 'gloo_init')
    target = str(tmp_path / 'shared-target')
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, 'preexisting.bin'), 'w') as f:
        f.write('old')
    mp.spawn(_seal_worker, args=(2, init_file, target, str(tmp_path)), nprocs=2, join=True)
    rank0 = json.loads((tmp_path / 'rank0.json').read_text())
    rank1 = json.loads((tmp_path / 'rank1.json').read_text())
    assert rank0['raised'] == 'RuntimeError: rank0 write failed'
    assert rank1['raised'] is not None and 'Another rank failed' in rank1['raised']
    for outcome in (rank0, rank1):
        assert outcome['target_exists']
        assert not outcome['marker_uploaded']
    assert os.path.isfile(os.path.join(target, 'preexisting.bin'))


def test_cache_key_is_s3_sha1_of_endpoint_and_path(tmp_path, monkeypatch):
    root = str(tmp_path / 'cache')
    monkeypatch.setenv('TWINKLE_REMOTE_CACHE_DIR', root)
    storage = S3Storage()
    endpoint = 'https://staging.example.com'
    monkeypatch.setattr(S3Storage, '_fs', property(lambda self: SimpleNamespace(endpoint_url=endpoint)))
    path = 's3://bucket/checkpoints/step-1'
    cache = storage._cache_dir(path, leaf='files')
    expected_key = 's3-' + hashlib.sha1(f'{endpoint}/{path}'.encode()).hexdigest()
    assert cache == os.path.join(root, expected_key, 'files')
    assert os.path.isdir(cache)


def test_same_path_on_two_endpoints_gets_two_caches(tmp_path, monkeypatch):
    root = str(tmp_path / 'cache')
    monkeypatch.setenv('TWINKLE_REMOTE_CACHE_DIR', root)
    storage = S3Storage()
    path = 's3://bucket/checkpoints/step-1'
    keys = []
    for endpoint in ('https://staging.example.com', 'https://prod.example.com'):
        monkeypatch.setattr(S3Storage, '_fs', property(lambda self, ep=endpoint: SimpleNamespace(endpoint_url=ep)))
        keys.append(storage._cache_dir(path, leaf='files'))
    assert keys[0] != keys[1]
    # Independent oracle: the two keys are exactly the two endpoint-salted sha1 digests.
    expected = {
        's3-' + hashlib.sha1(f'{ep}/{path}'.encode()).hexdigest() for ep in
        ('https://staging.example.com', 'https://prod.example.com')
    }
    assert {os.path.basename(os.path.dirname(k)) for k in keys} == expected

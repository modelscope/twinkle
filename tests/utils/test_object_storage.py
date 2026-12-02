# Copyright (c) ModelScope Contributors. All rights reserved.
"""Object storage against a local mock S3 (moto): region config, batched / range-parallel
transfers, pattern-filtered reads, configurable staging, remote retention and background upload + seal."""
import os
import shutil
import socket
import tempfile
import time
import unittest
from unittest import mock

import json

try:
    import s3fs
    from moto.server import ThreadedMotoServer
except ImportError:  # pragma: no cover
    s3fs = None

from twinkle.utils import storage as st

BUCKET = 'twinkle-storage-test'


class TestStorageConfig(unittest.TestCase):

    def test_region_overrides_and_merges_client_kwargs(self):
        import fsspec.config
        with mock.patch.dict(fsspec.config.conf, {'s3': {'client_kwargs': {'endpoint_url': 'http://x'}}}):
            self.assertEqual(st.StorageConfig().fs_options('s3://'), {})
            config = st.StorageConfig(region='ap-northeast-1')
            self.assertEqual(config.fs_options('s3://')['client_kwargs'], {
                'endpoint_url': 'http://x',
                'region_name': 'ap-northeast-1'
            })
            self.assertEqual(config.fs_options('oss://'), {})

    def test_staging_root(self):
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': f'{tmp}/stage'}):
                self.assertEqual(st._staging_root(memory=False), f'{tmp}/stage')
                self.assertTrue(os.path.isdir(f'{tmp}/stage'))
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache'}):
                os.environ.pop('TWINKLE_REMOTE_STAGING_DIR', None)
                self.assertEqual(st._staging_root(memory=False), f'{tmp}/cache/staging')
        finally:
            shutil.rmtree(tmp)

    def test_patterns(self):
        self.assertTrue(st._pattern_allows('a/model.safetensors', None, ['*.pt']))
        self.assertFalse(st._pattern_allows('global_step5/optim.pt', None, ['global_step*/*']))
        self.assertFalse(st._pattern_allows('config.json', ['*.safetensors'], None))


@unittest.skipIf(s3fs is None, 'requires s3fs and moto[server]')
class TestS3(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedMotoServer(ip_address='127.0.0.1', port=0)
        cls.server.start()
        host, port = cls.server.get_host_and_port()
        cls.env = mock.patch.dict(os.environ, {
            'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
            'AWS_ENDPOINT_URL': f'http://{host}:{port}'})
        cls.env.start()
        s3fs.S3FileSystem.clear_instance_cache()
        cls.fs = s3fs.S3FileSystem()
        cls.fs.mkdir(BUCKET)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.server.stop()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache_env = mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': f'{self.tmp}/cache'})
        self.cache_env.start()
        self.prefix = f'{BUCKET}/{self._testMethodName}'
        s3fs.S3FileSystem.clear_instance_cache()

    def tearDown(self):
        self.cache_env.stop()
        if self.fs.exists(self.prefix):
            self.fs.rm(self.prefix, recursive=True)
        shutil.rmtree(self.tmp)

    # ------------------------------------------------------------------ reads
    def test_read_dir_patterns_prune_and_large_ranges(self):
        big = os.urandom(3 * 2**20 + 12345)
        self.fs.pipe({f'{self.prefix}/ck/config.json': b'{}', f'{self.prefix}/ck/model.safetensors': big,
                      f'{self.prefix}/ck/optimizer.pt': b'opt', f'{self.prefix}/ck/sub/x.txt': b'x'})
        url = f's3://{self.prefix}/ck'
        knobs = {'TWINKLE_STORAGE_CHUNKSIZE': str(2**20), 'TWINKLE_STORAGE_MAX_CONCURRENCY': '3'}
        with mock.patch.dict(os.environ, knobs):
            with mock.patch.object(st.RemoteCache, 'get_ranges', wraps=st.RemoteCache.get_ranges) as ranges:
                local = st.to_local(url, ignore_patterns=['*.pt'])
                self.assertEqual(ranges.call_count, 1)  # only the 3 MiB object goes through parallel ranges
        with open(f'{local}/model.safetensors', 'rb') as f:
            self.assertEqual(f.read(), big)
        self.assertFalse(os.path.exists(f'{local}/optimizer.pt'))
        self.assertTrue(os.path.exists(f'{local}/sub/x.txt'))
        # unfiltered read fetches the rest; a later filtered read must not prune what it filtered out
        st.to_local(url)
        self.assertTrue(os.path.exists(f'{local}/optimizer.pt'))
        st.to_local(url, ignore_patterns=['*.pt'])
        self.assertTrue(os.path.exists(f'{local}/optimizer.pt'))
        # an object deleted remotely is pruned; an overwritten one is re-fetched
        self.fs.rm(f'{self.prefix}/ck/sub/x.txt')
        self.fs.pipe(f'{self.prefix}/ck/config.json', b'{"v": 2}')
        self.fs.invalidate_cache()
        st.to_local(url)
        self.assertFalse(os.path.exists(f'{local}/sub/x.txt'))
        with open(f'{local}/config.json') as f:
            self.assertEqual(json.load(f), {'v': 2})
        # nothing left to fetch: no transfer calls at all
        with mock.patch.object(s3fs.S3FileSystem, 'get') as get, \
                mock.patch.object(s3fs.S3FileSystem, 'cat_ranges') as cr:
            st.to_local(url)
            get.assert_not_called()
            cr.assert_not_called()

    def test_reads_are_batched(self):
        self.fs.pipe({f'{self.prefix}/d/f{i}.json': b'{}' for i in range(6)})
        with mock.patch.object(s3fs.S3FileSystem, 'get', wraps=self.fs.get) as get:
            st.to_local(f's3://{self.prefix}/d')
        self.assertEqual(get.call_count, 1)
        self.assertEqual(len(get.call_args[0][0]), 6)

    # ------------------------------------------------------------------ writes
    def test_upload_batched_markers_last_and_staging_root(self):
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': f'{self.tmp}/stage'}):
            lease = st.S3Storage().write_lease(f's3://{self.prefix}/out/checkpoint-1', markers=('trainer_state.json', ))
        self.assertTrue(lease.path.startswith(f'{self.tmp}/stage'))
        for name in ['a.bin', 'b/c.bin', 'trainer_state.json']:
            os.makedirs(os.path.dirname(os.path.join(lease.path, name)), exist_ok=True)
            with open(os.path.join(lease.path, name), 'w') as f:
                f.write(name)
        calls = []
        real_put = s3fs.S3FileSystem.put

        def spy(fs_self, lpath, rpath, *a, **k):
            calls.append(sorted(os.path.basename(p) for p in lpath))
            return real_put(fs_self, lpath, rpath, *a, **k)

        with mock.patch.object(s3fs.S3FileSystem, 'put', spy):
            lease.commit()
        self.assertEqual(calls, [['a.bin', 'c.bin'], ['trainer_state.json']])  # one batch, then the markers
        self.assertTrue(self.fs.exists(f'{self.prefix}/out/checkpoint-1/b/c.bin'))
        self.assertFalse(os.path.exists(lease.path))

    # ------------------------------------------------------------------ retention
    def _upload(self, *names, complete=True):
        """Upload checkpoints in this order, one second apart (S3 LastModified has second resolution)."""
        for name in names:
            files = {f'{self.prefix}/out/{name}/weights.bin': b'x'}
            if complete:
                files[f'{self.prefix}/out/{name}/trainer_state.json'] = b'{}'
            self.fs.pipe(files)
            time.sleep(1.1)

    def _remote_ckpts(self):
        self.fs.invalidate_cache()
        return sorted(p.rsplit('/', 1)[1] for p in self.fs.ls(f'{self.prefix}/out'))

    def _configure(self, **settings):
        """Set the process-wide storage configuration for the rest of the test."""
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        st.configure(st.StorageConfig(**settings))

    def test_remote_rotation_orders_by_object_time_not_name(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._upload('checkpoint-0', complete=False)  # an earlier crashed upload
        # Upload order differs from the names' step order, and one name carries a word before the step.
        self._upload('checkpoint-20', 'checkpoint-10', 'checkpoint-step-5', 'checkpoint-30')
        self._upload('checkpoint-40', complete=False)  # another rank's in-flight upload of the next save
        self.fs.pipe(f'{self.prefix}/out/notes/readme.txt', b'not a checkpoint')
        rotate_checkpoints(out, f'{out}/checkpoint-30', save_total_limit=2)
        # Kept: the current save, the newest other completed one (by time), the in-flight partial, and the
        # unrelated dir. Removed: the crashed partial and the two oldest uploads.
        self.assertEqual(self._remote_ckpts(), ['checkpoint-30', 'checkpoint-40', 'checkpoint-step-5', 'notes'])

    def test_remote_rotation_keeps_partials_when_the_current_save_is_empty(self):
        # Without the current save's object times there is nothing to tell a crashed partial from an in-flight
        # one, so none is removed.
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._upload('checkpoint-1', complete=False)
        self._upload('checkpoint-2')
        rotate_checkpoints(out, f'{out}/checkpoint-3', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), ['checkpoint-1', 'checkpoint-2'])

    # ------------------------------------------------------------------ background upload + seal
    def _lease_with_files(self, step):
        lease = st.S3Storage().write_lease(f's3://{self.prefix}/out/checkpoint-{step}',
                                           markers=('trainer_state.json', ))
        for name in ('w.bin', 'trainer_state.json'):
            with open(os.path.join(lease.path, name), 'w') as f:
                f.write(name)
        return lease

    def _uploaded(self, step, name):
        self.fs.invalidate_cache()
        return self.fs.exists(f'{self.prefix}/out/checkpoint-{step}/{name}')

    def test_background_commit_seals_at_the_next_commit(self):
        self._configure(upload_mode='background')
        rotated = []
        first = self._lease_with_files(1)
        first.rotate = lambda: rotated.append(1)
        first.commit()  # returns once staged: the backend's save() is unchanged
        st._FsspecStorage.uploads.pending[0][1].result()  # the upload itself ran on the uploader thread ...
        self.assertTrue(self._uploaded(1, 'w.bin'))
        self.assertFalse(self._uploaded(1, 'trainer_state.json'))  # ... not sealed yet
        self.assertEqual(rotated, [])
        second = self._lease_with_files(2)
        second.commit()  # the next save seals the previous one first
        self.assertTrue(self._uploaded(1, 'trainer_state.json'))
        self.assertEqual(rotated, [1])
        self.assertFalse(os.path.exists(first.path))
        st.Storage.seal_uploads()  # end of training: the last one is sealed too
        self.assertTrue(self._uploaded(2, 'trainer_state.json'))

    def test_model_join_seals_pending_uploads(self):
        from twinkle.model.base import TrainableModel

        class _Model:
            _async_write_future = None
            _pending_write_leases = None

        _Model._join_async_save = TrainableModel._join_async_save
        self._configure(upload_mode='background')
        lease = self._lease_with_files(3)
        lease.commit()
        _Model()._join_async_save()  # what wait_async_saves() / the next save run
        self.assertTrue(self._uploaded(3, 'trainer_state.json'))

    def test_failed_background_upload_is_never_sealed(self):
        self._configure(upload_mode='background')
        lease = self._lease_with_files(4)

        def failing_flush():
            lease.storage._fs.pipe(f'{self.prefix}/out/checkpoint-4/w.bin', b'half')
            raise OSError('network')

        lease.flush_files = failing_flush
        lease.commit()
        with self.assertRaises(OSError):
            st.Storage.seal_uploads()
        # A failed save is never sealed: no completion marker reaches the bucket, so a resume refuses the
        # directory and the next rotation sweeps it (the shared target itself is not deleted on abort).
        self.assertFalse(self._uploaded(4, 'trainer_state.json'))
        self.assertFalse(os.path.exists(lease.path))

    def test_sync_policy_commits_in_place(self):
        self._configure(upload_mode='sync')
        lease = self._lease_with_files(5)
        lease.commit()
        self.assertTrue(self._uploaded(5, 'trainer_state.json'))
        self.assertEqual(st._FsspecStorage.uploads.pending, [])

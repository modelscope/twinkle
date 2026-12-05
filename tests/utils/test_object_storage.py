# Copyright (c) ModelScope Contributors. All rights reserved.
"""Object storage against a local mock S3 (moto): region config, batched / range-parallel
transfers, pattern-filtered reads, configurable staging, remote retention, background upload + seal,
and the node-local stream reader."""
import os
import shutil
import socket
import tempfile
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
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.dict(fsspec.config.conf, {'s3': {'client_kwargs': {'endpoint_url': 'http://x'}}}):
            os.environ.pop('TWINKLE_STORAGE_REGION', None)
            self.assertEqual(st.storage_options('s3://'), {})
            st.configure(region='ap-northeast-1')
            self.assertEqual(st.storage_options('s3://')['client_kwargs'], {
                'endpoint_url': 'http://x',
                'region_name': 'ap-northeast-1'
            })
            self.assertEqual(st.storage_options('oss://'), {})
            os.environ.pop('TWINKLE_STORAGE_REGION', None)

    def test_staging_root(self):
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': f'{tmp}/stage'}):
                self.assertEqual(st.staging_root(), f'{tmp}/stage')
                self.assertTrue(os.path.isdir(f'{tmp}/stage'))
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache'}):
                os.environ.pop('TWINKLE_REMOTE_STAGING_DIR', None)
                self.assertEqual(st.staging_root(), f'{tmp}/cache/staging')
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
            with mock.patch.object(st._FsspecStorage, '_get_ranges', wraps=st._FsspecStorage._get_ranges) as ranges:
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
    def _make_ckpts(self, steps, partial=()):
        for step in steps:
            self.fs.pipe(f'{self.prefix}/out/checkpoint-{step}/trainer_state.json', b'{}')
        for step in partial:
            self.fs.pipe(f'{self.prefix}/out/checkpoint-{step}/weights.bin', b'x')

    def _remote_ckpts(self):
        self.fs.invalidate_cache()
        return sorted(int(p.rsplit('-', 1)[1]) for p in self.fs.ls(f'{self.prefix}/out'))

    def _policy(self, **settings):
        """Patch the process-wide storage policy for one block."""
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('TWINKLE_STORAGE_POLICY', None)
        st.configure(**settings)

    def test_remote_save_total_limit(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._make_ckpts([1, 2, 3, 4], partial=[0])  # an earlier crashed upload
        self._policy(remote_save_total_limit=-1)
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), [1, 2, 3, 4])  # all completed kept, the partial cleaned
        self._policy(remote_save_total_limit=3)
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), [2, 3, 4])
        self._policy()
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=2)  # no policy limit: save_total_limit
        self.assertEqual(self._remote_ckpts(), [3, 4])
        with self.assertRaises(ValueError):
            st.configure(remote_save_total_limit=0)

    def test_rotation_keeps_later_in_flight_partials(self):
        # Another rank may already be uploading checkpoint-6 (no markers yet) while checkpoint-4 is sealed.
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._make_ckpts([2, 4], partial=[1, 6])
        self._policy(remote_save_total_limit=-1)
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), [2, 4, 6])  # earlier partial 1 cleaned, in-flight 6 kept
        self._policy()
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), [4, 6])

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
        self._policy(upload_mode='background')
        rotated = []
        first = self._lease_with_files(1)
        first.rotate = lambda: rotated.append(1)
        first.commit()  # returns once staged: the backend's save() is unchanged
        st._uploads._pending[0][1].result()  # the upload itself ran on the uploader thread ...
        self.assertTrue(self._uploaded(1, 'w.bin'))
        self.assertFalse(self._uploaded(1, 'trainer_state.json'))  # ... not sealed yet
        self.assertEqual(rotated, [])
        second = self._lease_with_files(2)
        second.commit()  # the next save seals the previous one first
        self.assertTrue(self._uploaded(1, 'trainer_state.json'))
        self.assertEqual(rotated, [1])
        self.assertFalse(os.path.exists(first.path))
        st.seal_pending_uploads()  # end of training: the last one is sealed too
        self.assertTrue(self._uploaded(2, 'trainer_state.json'))

    def test_model_join_seals_pending_uploads(self):
        from twinkle.model.base import TrainableModel

        class _Model:
            _async_write_future = None
            _pending_write_leases = None

        _Model._join_async_save = TrainableModel._join_async_save
        self._policy(upload_mode='background')
        lease = self._lease_with_files(3)
        lease.commit()
        _Model()._join_async_save()  # what wait_async_saves() / the next save run
        self.assertTrue(self._uploaded(3, 'trainer_state.json'))

    def test_failed_background_upload_is_never_sealed(self):
        self._policy(upload_mode='background')
        lease = self._lease_with_files(4)

        def failing_flush():
            lease.storage._fs.pipe(f'{self.prefix}/out/checkpoint-4/w.bin', b'half')
            raise OSError('network')

        lease.flush_files = failing_flush
        lease.commit()
        with self.assertRaises(OSError):
            st.seal_pending_uploads()
        # A failed save is never sealed: no completion marker reaches the bucket, so a resume refuses the
        # directory and the next rotation sweeps it (the shared target itself is not deleted on abort).
        self.assertFalse(self._uploaded(4, 'trainer_state.json'))
        self.assertFalse(os.path.exists(lease.path))

    def test_sync_policy_commits_in_place(self):
        self._policy(upload_mode='sync')
        lease = self._lease_with_files(5)
        lease.commit()
        self.assertTrue(self._uploaded(5, 'trainer_state.json'))
        self.assertEqual(st._uploads._pending, [])

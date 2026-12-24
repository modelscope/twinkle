# Copyright (c) ModelScope Contributors. All rights reserved.
"""Object storage against a local mock S3 (moto): region config, batched / range-parallel
transfers, pattern-filtered reads, configurable staging, remote retention and background upload + seal."""
import importlib.util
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
        fs = lease.storage._fs  # fsspec mirrors put onto the (cached) instance: spy on it
        real_put = fs.put

        def spy(lpath, rpath, *a, **k):
            calls.append(sorted(os.path.basename(p) for p in ([lpath] if isinstance(lpath, str) else lpath)))
            return real_put(lpath, rpath, *a, **k)

        with mock.patch.object(fs, 'put', spy):
            lease.commit()
        self.assertEqual(calls, [['a.bin', 'c.bin'], ['trainer_state.json']])  # one batch, then the markers
        self.assertTrue(self.fs.exists(f'{self.prefix}/out/checkpoint-1/b/c.bin'))
        self.assertFalse(os.path.exists(lease.path))

    # ------------------------------------------------------------------ retention
    def _upload(self, *names, complete=True, manifest=True, legacy=False):
        """Upload checkpoints in this order, one second apart (S3 LastModified has second resolution).

        This version's save: an in-progress marker first; a complete one then gets its markers and its manifest,
        which replaces the marker. ``legacy=True``: what a pre-manifest twinkle left (no marker, no manifest).
        """
        for name in names:
            base = f'{self.prefix}/out/{name}'
            if not legacy:
                self.fs.pipe(f'{base}/{st.IN_PROGRESS}', b'')
            files = {f'{base}/weights.bin': b'x'}
            if complete:
                files[f'{base}/trainer_state.json'] = b'{}'
            self.fs.pipe(files)
            if complete and manifest and not legacy:
                body = {'version': 1, 'files': {'trainer_state.json': 2, 'weights.bin': 1}}
                self.fs.pipe(f'{base}/{st.MANIFEST}', json.dumps(body).encode())
                self.fs.rm(f'{base}/{st.IN_PROGRESS}')
            time.sleep(1.1)

    def _remote_ckpts(self):
        self.fs.invalidate_cache()
        return sorted(p.rsplit('/', 1)[1] for p in self.fs.ls(f'{self.prefix}/out', refresh=True))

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

    def test_remote_rotation_of_a_custom_prefix_family(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._upload('math-grpo-checkpoint-9', 'checkpoint-1', 'math-grpo-checkpoint-3', 'math-grpo-checkpoint-6')
        rotate_checkpoints(out, f'{out}/math-grpo-checkpoint-6', save_total_limit=2)
        # Ordered by manifest seq (upload order), not by step: the oldest upload, step 9, goes.
        self.assertEqual(self._remote_ckpts(), ['checkpoint-1', 'math-grpo-checkpoint-3', 'math-grpo-checkpoint-6'])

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

    # ------------------------------------------------------------------ completion manifest
    def _manifest(self, step):
        self.fs.invalidate_cache()
        return json.loads(self.fs.cat_file(f'{self.prefix}/out/checkpoint-{step}/{st.MANIFEST}'))

    def test_seal_uploads_the_manifest_last_listing_every_file(self):
        order = []
        fs = st.S3Storage()._fs  # fsspec mirrors put / pipe_file onto the (cached) instance: spy on it
        real_put, real_pipe = fs.put, fs.pipe_file

        def put(lpath, rpath, *a, **k):
            order.extend(os.path.basename(p) for p in ([lpath] if isinstance(lpath, str) else lpath))
            return real_put(lpath, rpath, *a, **k)

        def pipe_file(path, data, *a, **k):
            order.append(os.path.basename(path))
            return real_pipe(path, data, *a, **k)

        with mock.patch.object(fs, 'put', put), mock.patch.object(fs, 'pipe_file', pipe_file):
            lease = self._lease_with_files(6)
            lease.commit()
        # the in-progress marker when the save starts, then files, markers, and the manifest last
        # (the second manifest write records the seal's own server time, which orders saves)
        self.assertEqual(order, [st.IN_PROGRESS, 'w.bin', 'trainer_state.json', st.MANIFEST, st.MANIFEST])
        manifest = self._manifest(6)
        self.assertEqual(manifest['files'], {'trainer_state.json': 18, 'w.bin': 5})  # with every file's size
        self.assertFalse(self._uploaded(6, st.IN_PROGRESS))  # the manifest replaced the in-progress marker

    def test_a_partial_with_config_files_is_not_taken_as_complete(self):
        # config.json / adapter_config.json go up with the weights, before the markers: an upload of this version
        # cut off after them used to count as a complete checkpoint.
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self.fs.pipe({f'{self.prefix}/out/checkpoint-1/{st.IN_PROGRESS}': b'',
                      f'{self.prefix}/out/checkpoint-1/config.json': b'{}',
                      f'{self.prefix}/out/checkpoint-1/adapter_config.json': b'{}'})
        time.sleep(1.1)
        self._upload('checkpoint-2', 'checkpoint-3')
        rotate_checkpoints(out, f'{out}/checkpoint-3', save_total_limit=3)
        self.assertEqual(self._remote_ckpts(), ['checkpoint-2', 'checkpoint-3'])  # not kept as a checkpoint: removed

    def test_rotation_keeps_pre_manifest_checkpoints(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._upload('checkpoint-1', legacy=True)  # saved by an older twinkle
        self._upload('checkpoint-2', 'checkpoint-3')
        rotate_checkpoints(out, f'{out}/checkpoint-3', save_total_limit=2)
        # Counted and ordered by its newest object like the others: the oldest of the three goes -- the legacy one.
        self.assertEqual(self._remote_ckpts(), ['checkpoint-2', 'checkpoint-3'])

    def test_rotation_lists_only_the_current_save_and_partials(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._upload('checkpoint-1', 'checkpoint-2', 'checkpoint-3')
        with mock.patch.object(st._FsspecStorage, 'list_files', wraps=st.S3Storage().list_files) as listed:
            rotate_checkpoints(out, f'{out}/checkpoint-3', save_total_limit=2)
        listed.assert_not_called()  # completed checkpoints are ordered by their manifest alone
        self.assertEqual(self._remote_ckpts(), ['checkpoint-2', 'checkpoint-3'])

    def test_resume_refuses_a_checkpoint_missing_files_its_manifest_lists(self):
        self._upload('checkpoint-7')
        self.fs.rm(f'{self.prefix}/out/checkpoint-7/weights.bin')
        with self.assertRaisesRegex(FileNotFoundError, 'manifest lists are missing or changed'):
            st.to_local(f's3://{self.prefix}/out/checkpoint-7', require=('trainer_state.json', ))

    def test_resume_refuses_a_checkpoint_without_manifest_or_markers(self):
        self._upload('checkpoint-8', complete=False)
        with self.assertRaisesRegex(FileNotFoundError, 'incomplete'):
            st.to_local(f's3://{self.prefix}/out/checkpoint-8', require=('trainer_state.json', ))

    def test_resume_accepts_a_pre_manifest_checkpoint_on_its_markers(self):
        self._upload('checkpoint-9', legacy=True)
        local = st.to_local(f's3://{self.prefix}/out/checkpoint-9', require=('trainer_state.json', ))
        self.assertTrue(os.path.exists(os.path.join(local, 'weights.bin')))

    def test_a_failure_after_the_markers_raises_and_drops_the_staging(self):
        lease = self._lease_with_files(10)

        def failing_rotation():
            raise OSError('rotation failed')

        lease.rotate = failing_rotation
        with self.assertRaisesRegex(OSError, 'rotation failed'):
            lease.commit()
        self.assertFalse(os.path.exists(lease.path))

    def test_a_missing_object_range_raises_its_storage_error(self):
        # Real s3fs: a failed range comes back from cat_ranges as an exception object.
        tmp = os.path.join(self.tmp, 'x.part')
        with self.assertRaises(FileNotFoundError):
            st.RemoteCache.get_ranges(st.S3Storage()._fs, f'{self.prefix}/missing.bin', 4 * 2**20, tmp, 2**20)

    # ------------------------------------------------------------------ pins of finished reads, leases, resumes
    def _pins_of(self, url):
        storage = st.S3Storage()
        entry = storage.cache.entry(storage._cache_key(url))
        pin = st.RemoteCache._pins.get(entry)
        return (pin[1] if pin else 0), entry in st.RemoteCache._holds

    def test_a_read_dir_block_releases_its_pin_and_to_local_holds_once(self):
        self.fs.pipe(f'{self.prefix}/ck/a.bin', b'a')
        url = f's3://{self.prefix}/ck'
        with st.S3Storage().read_dir(url):
            self.assertEqual(self._pins_of(url), (1, False))
        self.assertEqual(self._pins_of(url), (0, False))  # released at the end of the block
        st.to_local(url)
        st.to_local(url)
        self.assertEqual(self._pins_of(url), (1, True))  # one hold, however often it is read
        st.release_local(url)
        self.assertEqual(self._pins_of(url), (0, False))

    def test_a_media_read_does_not_keep_its_entry_pinned(self):
        from twinkle.utils.vision_tools import load_mm_file
        self.fs.pipe(f'{self.prefix}/img.png', b'\x89PNG')
        url = f's3://{self.prefix}/img.png'
        with mock.patch('twinkle.utils.safe_media.checked_media_path', side_effect=lambda p: p):
            self.assertEqual(load_mm_file(url).read(), b'\x89PNG')
        self.assertEqual(self._pins_of(url), (0, False))

    def test_a_failed_earlier_seal_drops_the_new_lease(self):
        lease = self._lease_with_files(11)
        with mock.patch.object(st.UploadQueue, 'seal_all', side_effect=OSError('earlier upload failed')):
            with self.assertRaisesRegex(OSError, 'earlier upload failed'):
                lease.commit()
        self.assertFalse(os.path.exists(lease.path))
        self.assertIsNone(lease._staging_fd)

    def test_a_corrupt_manifest_counts_as_incomplete(self):
        self._upload('checkpoint-12')
        self.fs.pipe(f'{self.prefix}/out/checkpoint-12/{st.MANIFEST}', b'{not json')
        with self.assertRaises(st.ManifestError):
            st.S3Storage().read_manifest(f's3://{self.prefix}/out/checkpoint-12')
        # never resumed (even though its markers are there), and left alone by rotation
        with self.assertRaisesRegex(FileNotFoundError, 'not resumable'):
            st.to_local(f's3://{self.prefix}/out/checkpoint-12', require=('trainer_state.json', ))
        from twinkle.model.base import rotate_checkpoints
        self._upload('checkpoint-13', 'checkpoint-14')
        out = f's3://{self.prefix}/out'
        rotate_checkpoints(out, f'{out}/checkpoint-14', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), ['checkpoint-12', 'checkpoint-14'])

    @unittest.skipIf(importlib.util.find_spec('megatron') is None, 'requires megatron-core')
    def test_megatron_resume_checks_completeness_before_reading(self):
        from twinkle.model.megatron import megatron
        self._upload('checkpoint-13', legacy=True)  # an old checkpoint: markers but no iteration tracker
        with self.assertRaisesRegex(FileNotFoundError, 'latest_checkpointed_iteration.txt'):
            megatron.MegatronModel.load(mock.MagicMock(), 'checkpoint-13', output_dir=f's3://{self.prefix}/out',
                                        load_optimizer=True)

    @unittest.skipIf(importlib.util.find_spec('megatron') is None, 'requires megatron-core')
    def test_megatron_resume_without_a_tracker_raises(self):
        from twinkle.model.megatron import megatron
        tmp = tempfile.mkdtemp(dir=self.tmp)
        model = mock.MagicMock()
        model._read_iteration = megatron.MegatronModel._read_iteration  # the real tracker read
        with self.assertRaisesRegex(FileNotFoundError, 'No Megatron checkpoint to resume'):
            megatron.MegatronModel._load_mcore_optimizer(model, tmp)

    def test_transformers_resume_checks_completeness_before_reading(self):
        from twinkle.model.transformers import transformers
        self._upload('checkpoint-14', complete=False)
        with self.assertRaisesRegex(FileNotFoundError, 'incomplete'):
            transformers.TransformersModel.load(mock.MagicMock(), 'checkpoint-14', output_dir=f's3://{self.prefix}/out',
                                                load_optimizer=True)

    # ------------------------------------------------------------------ second review round
    def test_rotation_keeps_pre_manifest_weights_only_checkpoints(self):
        # Saved by the previous twinkle without the optimizer: no trainer_state.json, no manifest.
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self.fs.pipe({f'{self.prefix}/out/checkpoint-step-5/adapter_config.json': b'{}',
                      f'{self.prefix}/out/checkpoint-step-5/adapter_model.safetensors': b'w'})
        self.fs.pipe({f'{self.prefix}/out/checkpoint-100/config.json': b'{}',
                      f'{self.prefix}/out/checkpoint-100/model.safetensors': b'w'})
        time.sleep(1.1)
        self._upload('checkpoint-step-10')
        rotate_checkpoints(out, f'{out}/checkpoint-step-10', save_total_limit=10)
        self.assertEqual(self._remote_ckpts(), ['checkpoint-100', 'checkpoint-step-10', 'checkpoint-step-5'])

    def test_an_interrupted_overwrite_is_not_resumed(self):
        url = f's3://{self.prefix}/out/checkpoint-15'
        self._lease_with_files(15).commit()  # a complete checkpoint ...
        lease = self._lease_with_files(15)  # ... saved again under the same name
        real_put = lease.storage._fs.put

        def put_one_then_fail(lpath, rpath, *a, **k):
            first = lpath[0] if isinstance(lpath, list) else lpath
            real_put(first, rpath[0] if isinstance(rpath, list) else rpath)  # one file lands ...
            raise OSError('network died')  # ... then the connection drops

        with mock.patch.object(lease.storage._fs, 'put', side_effect=put_one_then_fail):
            with self.assertRaisesRegex(OSError, 'network died'):
                lease.commit()
        with self.assertRaisesRegex(FileNotFoundError, 'never finished'):
            st.to_local(url, require=('trainer_state.json', ))

    def test_an_overwrite_with_fewer_files_hides_the_old_ones(self):
        url = f's3://{self.prefix}/out/checkpoint-16'
        lease = self._lease_with_files(16)
        with open(os.path.join(lease.path, 'rng_state_rank_7.pt'), 'w') as f:
            f.write('old rank')
        lease.commit()
        time.sleep(1.1)  # an earlier save's objects are at least a second older (S3 times are in seconds)
        self._lease_with_files(16).commit()  # the same name, now without the rank-7 file
        local = st.to_local(url, require=('trainer_state.json', ))
        self.assertFalse(os.path.exists(os.path.join(local, 'rng_state_rank_7.pt')))  # not in its manifest

    def test_uploads_bound_the_bytes_in_flight(self):
        lease = st.S3Storage().write_lease(f's3://{self.prefix}/out/checkpoint-17')
        sizes = {f'small-{i}.bin': 2**20 for i in range(5)}
        sizes['large.bin'] = st._UPLOAD_SMALL_BYTES + 1
        for name, size in sizes.items():
            with open(os.path.join(lease.path, name), 'wb') as f:
                f.truncate(size)
        fs = lease.storage._fs
        real_put, calls = fs.put, []

        def put(lpath, rpath, *a, **k):
            paths = [lpath] if isinstance(lpath, str) else lpath
            calls.append((sorted(os.path.basename(p) for p in paths), sum(os.path.getsize(p) for p in paths)))
            return real_put(lpath, rpath, *a, **k)

        with mock.patch.object(st, '_UPLOAD_BATCH_BYTES', 3 * 2**20), mock.patch.object(fs, 'put', put):
            lease.flush_files()
        self.assertIn((['large.bin'], sizes['large.bin']), calls)  # a large file goes alone
        small = [c for c in calls if c[0] != ['large.bin']]
        self.assertEqual(sorted(n for names, _ in small for n in names), sorted(n for n in sizes if 'small' in n))
        self.assertTrue(all(total <= 3 * 2**20 for _, total in small))  # each batch within the byte budget
        # ... even when the byte budget would fit it into a batch: s3fs uploads it multipart instead
        calls.clear()
        with mock.patch.object(st, '_UPLOAD_BATCH_BYTES', 10 * st._UPLOAD_SMALL_BYTES), \
                mock.patch.object(fs, 'put', put):
            lease.flush_files()
        self.assertIn((['large.bin'], sizes['large.bin']), calls)
        lease.abort()

    def test_files_added_to_a_sealed_checkpoint_join_its_manifest(self):
        url = f's3://{self.prefix}/out/checkpoint-18'
        self._lease_with_files(18).commit()
        with st.write_dir(url) as local:  # a sidecar written after the seal (scoring head, args.json)
            with open(os.path.join(local, 'scoring_head.json'), 'w') as f:
                f.write('{"head": 1}')
        with st.write_dir(f'{url}/converted/default') as local:  # a converted adapter below it
            with open(os.path.join(local, 'adapter_model.safetensors'), 'w') as f:
                f.write('converted')
        with st.write_dir(url) as local:  # replacing a file the manifest already lists
            with open(os.path.join(local, 'w.bin'), 'w') as f:
                f.write('a longer replacement')
        local = st.to_local(url, require=('trainer_state.json', ))
        self.assertTrue(os.path.exists(os.path.join(local, 'scoring_head.json')))
        self.assertTrue(os.path.exists(os.path.join(local, 'converted', 'default', 'adapter_model.safetensors')))
        with open(os.path.join(local, 'w.bin')) as f:
            self.assertEqual(f.read(), 'a longer replacement')

    def test_a_resave_waits_for_the_earlier_background_upload_of_the_same_target(self):
        from twinkle.model.base import TrainableModel

        class _Bare(TrainableModel):
            pass

        _Bare.__abstractmethods__ = frozenset()
        model = _Bare.__new__(_Bare)
        model._pending_write_leases, model._async_write_future = None, None
        self._configure(upload_mode='background')
        target = f's3://{self.prefix}/out/checkpoint-19'
        self._lease_with_files(19).commit()  # its upload and seal are still pending
        model._join_saves_to(target)  # what save() runs before the next write_lease of the same target
        self.assertEqual(st.Storage.pending_targets(), set())
        self.assertTrue(self._uploaded(19, st.MANIFEST))
        model._join_saves_to(f's3://{self.prefix}/out/checkpoint-20')  # another target: nothing to wait for

    def test_a_resave_that_fails_before_uploading_keeps_the_previous_checkpoint(self):
        url = f's3://{self.prefix}/out/checkpoint-21'
        self._lease_with_files(21).commit()
        lease = self._lease_with_files(21)
        lease.abort(nothing_uploaded=True)  # e.g. save() raised before commit
        self.assertFalse(self._uploaded(21, st.IN_PROGRESS))
        local = st.to_local(url, require=('trainer_state.json', ))  # still the previous, complete checkpoint
        self.assertTrue(os.path.exists(os.path.join(local, 'w.bin')))

    def test_a_plain_read_refuses_an_unfinished_save(self):
        self._upload('checkpoint-22', complete=False)
        with self.assertRaisesRegex(FileNotFoundError, 'never finished'):
            st.to_local(f's3://{self.prefix}/out/checkpoint-22')  # a weights-only load, a hub push

    def test_an_object_resized_during_the_read_raises(self):
        self.fs.pipe(f'{self.prefix}/r/b.bin', b'12345')
        cache = st.RemoteCache()
        tree = os.path.join(self.tmp, 'resized')
        os.makedirs(tree)
        info = dict(st.S3Storage()._fs.info(f'{self.prefix}/r/b.bin'), size=3)  # listed before it grew
        with self.assertRaisesRegex(OSError, 'changed size'):
            cache.materialize(st.S3Storage()._fs, [(f'{self.prefix}/r/b.bin', info, 'b.bin')], tree)
        self.assertFalse(os.path.exists(os.path.join(tree, 'b.bin')))

    # ------------------------------------------------------------------ third review round
    def test_sidecars_written_before_the_seal_join_its_manifest(self):
        self._configure(upload_mode='background')
        url = f's3://{self.prefix}/out/checkpoint-23'
        lease = self._lease_with_files(23)  # stages w.bin and trainer_state.json
        lease.commit()  # queued: not sealed yet, no manifest
        with st.write_dir(url) as local:  # e.g. the scoring head, written right after save() returned
            with open(os.path.join(local, 'scoring_head.json'), 'w') as f:
                f.write('{"head": 1}')
        with st.write_dir(f'{url}/converted/default') as local:
            with open(os.path.join(local, 'adapter_model.safetensors'), 'w') as f:
                f.write('converted')
        with st.write_dir(url) as local:  # replaces a file the save itself staged
            with open(os.path.join(local, 'trainer_state.json'), 'w') as f:
                f.write('{"replaced": true}')
        st.Storage.seal_uploads()
        manifest = self._manifest(23)
        self.assertIn('scoring_head.json', manifest['files'])
        self.assertIn('converted/default/adapter_model.safetensors', manifest['files'])
        local = st.to_local(url, require=('trainer_state.json', ))  # readable: sizes are the bucket's
        self.assertTrue(os.path.exists(os.path.join(local, 'scoring_head.json')))
        self.assertTrue(os.path.exists(os.path.join(local, 'converted', 'default', 'adapter_model.safetensors')))

    def test_a_sidecar_into_an_unsealed_save_is_left_to_its_seal(self):
        # The manifest of an unsealed save does not exist yet: a sidecar written meanwhile (by any process) must
        # neither write one nor fail -- the seal lists it from the bucket.
        self._upload('checkpoint-24', complete=False)
        with st.write_dir(f's3://{self.prefix}/out/checkpoint-24') as local:
            with open(os.path.join(local, 'args.json'), 'w') as f:
                f.write('{}')
        self.assertFalse(self._uploaded(24, st.MANIFEST))
        self.assertTrue(self._uploaded(24, 'args.json'))

    def test_a_sealed_manifest_is_not_extended_once_a_resave_started(self):
        # manifest + in-progress marker: a re-save started; a sidecar must not touch the old manifest
        self._upload('checkpoint-25')
        base = f'{self.prefix}/out/checkpoint-25'
        self.fs.pipe(f'{base}/{st.IN_PROGRESS}', b'')
        before = self.fs.cat_file(f'{base}/{st.MANIFEST}')
        with st.write_dir(f's3://{base}') as local:
            with open(os.path.join(local, 'scoring_head.json'), 'w') as f:
                f.write('{}')
        self.fs.invalidate_cache()
        self.assertEqual(self.fs.cat_file(f'{base}/{st.MANIFEST}'), before)

    def test_a_sidecar_racing_a_resave_does_not_resurrect_the_old_manifest(self):
        self._upload('checkpoint-26')
        base = f'{self.prefix}/out/checkpoint-26'
        storage = st.S3Storage()
        fs, real_pipe = storage._fs, storage._fs.pipe_file

        def pipe_file(path, data, *a, **k):
            out = real_pipe(path, data, *a, **k)
            if path.endswith(st.MANIFEST):  # a re-save starts right after the sidecar's manifest write
                real_pipe(f'{base}/{st.IN_PROGRESS}', b'')
            return out

        with mock.patch.object(fs, 'pipe_file', pipe_file):
            with st.write_dir(f's3://{base}') as local:
                with open(os.path.join(local, 'scoring_head.json'), 'w') as f:
                    f.write('{}')
        self.fs.invalidate_cache()
        self.assertFalse(self.fs.exists(f'{base}/{st.MANIFEST}'))  # the re-save's own manifest will decide

    def test_a_storage_level_resave_seals_the_pending_upload_of_its_target_first(self):
        self._configure(upload_mode='background')
        self._lease_with_files(27).commit()  # queued, unsealed
        self.assertEqual(len(st.Storage.pending_targets()), 1)
        self._lease_with_files(27)  # a re-save of the same target, through the storage API alone
        self.assertEqual(st.Storage.pending_targets(), set())  # the earlier one was sealed first
        self.assertFalse(self._uploaded(27, st.MANIFEST))  # ... and the re-save's marking came after its seal
        self.assertTrue(self._uploaded(27, st.IN_PROGRESS))

    def test_a_failed_earlier_seal_puts_the_resaved_target_back(self):
        url = f's3://{self.prefix}/out/checkpoint-28'
        self._lease_with_files(28).commit()  # complete
        self._configure(upload_mode='background')
        lease = self._lease_with_files(28)  # marks it in progress, removing its manifest
        with mock.patch.object(st.UploadQueue, 'seal_all', side_effect=OSError('earlier upload failed')):
            with self.assertRaisesRegex(OSError, 'earlier upload failed'):
                lease.commit()
        local = st.to_local(url, require=('trainer_state.json', ))  # the previous checkpoint is back
        self.assertTrue(os.path.exists(os.path.join(local, 'w.bin')))

    # ------------------------------------------------------------------ fifth review round
    def test_a_resave_that_failed_on_its_own_files_keeps_the_previous_checkpoint(self):
        url = f's3://{self.prefix}/out/checkpoint-29'
        self._lease_with_files(29).commit()
        lease = self._lease_with_files(29)
        lease.fail(OSError('tokenizer write failed'))  # rank 0's own write, recorded by the save guard
        with self.assertRaisesRegex(OSError, 'tokenizer write failed'):
            lease.commit()
        local = st.to_local(url, require=('trainer_state.json', ))  # nothing went up: the old one is back
        self.assertTrue(os.path.exists(os.path.join(local, 'w.bin')))

    def test_nothing_uploads_after_a_failure(self):
        lease = self._lease_with_files(30)
        lease.fail(OSError('boom'))
        lease.flush_files()
        self.assertFalse(self._uploaded(30, 'w.bin'))
        lease.abort()

    def test_a_rank_file_missing_from_the_bucket_fails_the_seal(self):
        lease = self._lease_with_files(31)
        real = lease.storage._upload_lease

        def drop_w_bin(lease_, *, markers):
            real(lease_, markers=markers)
            if not markers:
                self.fs.rm(f'{self.prefix}/out/checkpoint-31/w.bin')  # lost on the way

        with mock.patch.object(lease.storage, '_upload_lease', side_effect=drop_w_bin):
            with self.assertRaisesRegex(OSError, 'not in the bucket'):
                lease.commit()
        self.assertFalse(self._uploaded(31, st.MANIFEST))

    def test_saves_sealed_within_one_second_rotate_in_order(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        for step in (9, 10, 11):  # fast, small saves: all within the same second
            lease = self._lease_with_files(step)
            lease.rotate = (lambda s=step: rotate_checkpoints(out, f'{out}/checkpoint-{s}', save_total_limit=2))
            # S3 times have 1 s resolution: pin them, so only the manifest's seq can tell these saves apart
            with mock.patch.object(st, '_info_mtime_ns', return_value=0):
                lease.commit()
        self.assertEqual(self._remote_ckpts(), ['checkpoint-10', 'checkpoint-11'])

    def test_a_same_second_resave_does_not_list_the_earlier_saves_leftovers(self):
        url = f's3://{self.prefix}/out/checkpoint-32'
        lease = self._lease_with_files(32)
        with open(os.path.join(lease.path, 'optimizer.pt'), 'w') as f:
            f.write('old optimizer')
        lease.commit()
        self._lease_with_files(32).commit()  # at once, without the optimizer
        self.assertNotIn('optimizer.pt', self._manifest(32)['files'])
        local = st.to_local(url, require=('trainer_state.json', ))
        self.assertFalse(os.path.exists(os.path.join(local, 'optimizer.pt')))

    def test_a_sidecar_landing_while_the_manifest_is_written_is_taken_in(self):
        # The window between the seal's listing and its manifest write: a sidecar (new, or replacing a file the
        # listing already saw) lands there.
        lease = self._lease_with_files(33)
        storage, base = lease.storage, f'{self.prefix}/out/checkpoint-33'
        real_pipe, landed = storage._fs.pipe_file, []

        def pipe_file(path, data, *a, **k):
            if path.endswith(st.MANIFEST) and not landed:
                landed.append(True)
                self.fs.pipe({f'{base}/scoring_head.json': b'{"head": 1}',
                              f'{base}/w.bin': b'a longer replacement'})
            return real_pipe(path, data, *a, **k)

        with mock.patch.object(storage._fs, 'pipe_file', side_effect=pipe_file):
            lease.commit()
        manifest = self._manifest(33)
        self.assertIn('scoring_head.json', manifest['files'])
        self.assertEqual(manifest['files']['w.bin'], len(b'a longer replacement'))
        local = st.to_local(f's3://{base}', require=('trainer_state.json', ))  # readable, sizes match
        self.assertTrue(os.path.exists(os.path.join(local, 'scoring_head.json')))

    def test_a_byte_identical_sidecar_in_a_resave_stays_in_the_manifest(self):
        base = f'{self.prefix}/out/checkpoint-34'
        with st.write_dir(f's3://{base}') as local:  # an earlier, unsealed save's sidecar (crash after commit)
            with open(os.path.join(local, 'head_meta.json'), 'w') as f:
                f.write('{"head": 1}')
        time.sleep(1.1)
        lease = self._lease_with_files(34)  # the re-save of that name
        with st.write_dir(f's3://{base}') as local:  # the same sidecar again: identical bytes, identical ETag
            with open(os.path.join(local, 'head_meta.json'), 'w') as f:
                f.write('{"head": 1}')
        lease.commit()
        self.assertIn('head_meta.json', self._manifest(34)['files'])

    def test_extending_an_older_manifest_keeps_the_rotation_order(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        for step in (35, 36):
            self._lease_with_files(step).commit()
            time.sleep(1.1)
        with st.write_dir(f'{out}/checkpoint-35') as local:  # a late sidecar into the OLDER checkpoint
            with open(os.path.join(local, 'note.json'), 'w') as f:
                f.write('{}')
        time.sleep(1.1)
        self._lease_with_files(37).commit()
        rotate_checkpoints(out, f'{out}/checkpoint-37', save_total_limit=2)
        self.assertEqual(self._remote_ckpts(), ['checkpoint-36', 'checkpoint-37'])  # 35 is still the oldest


class TestMegatronFailureWiring(unittest.TestCase):
    """No S3 needed: the GPU CI job (megatron-core, no s3fs) runs these."""

    @unittest.skipIf(importlib.util.find_spec('megatron') is None, 'requires megatron-core')
    def test_megatron_tokenizer_failure_goes_to_the_seal(self):
        from twinkle.model.megatron import megatron
        model, lease = mock.MagicMock(), mock.MagicMock()
        model._save_tokenizer.side_effect = OSError('tokenizer write failed')
        megatron.MegatronModel._save_tokenizer_into(model, lease, '/x')  # does not raise on the last rank alone
        self.assertEqual(str(lease.fail.call_args.args[0]), 'tokenizer write failed')

    @unittest.skipIf(importlib.util.find_spec('megatron') is None, 'requires megatron-core')
    def test_megatron_hf_export_raises_a_rank0_config_failure_after_the_exchange(self):
        from twinkle.model.megatron import megatron
        model = mock.MagicMock()
        model._export_hf_config.return_value.save_pretrained.side_effect = OSError('config write failed')
        model.strategy.unwrap_model.return_value = [mock.MagicMock()]
        exchanged = []
        with mock.patch.object(megatron.WriteLease, 'gather_outcome',
                               side_effect=lambda e: exchanged.append(e) or e):
            with self.assertRaisesRegex(OSError, 'config write failed'):
                megatron.MegatronModel._save_hf_format(model, os.path.join(tempfile.mkdtemp(), 'hf'), '')
        self.assertEqual([str(e) for e in exchanged], ['config write failed'])  # exchanged before raising

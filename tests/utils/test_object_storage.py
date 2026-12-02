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

    def test_remote_save_total_limit(self):
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._make_ckpts([1, 2, 3, 4], partial=[0])  # an earlier crashed upload
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1, remote_save_total_limit=-1)
        self.assertEqual(self._remote_ckpts(), [1, 2, 3, 4])  # all completed kept, the partial cleaned
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1, remote_save_total_limit=3)
        self.assertEqual(self._remote_ckpts(), [2, 3, 4])
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=2)  # falls back to save_total_limit
        self.assertEqual(self._remote_ckpts(), [3, 4])
        with self.assertRaises(ValueError):
            rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=None, remote_save_total_limit=0)

    def test_rotation_keeps_later_in_flight_partials(self):
        # Another rank may already be uploading checkpoint-6 (no markers yet) while checkpoint-4 is sealed.
        from twinkle.model.base import rotate_checkpoints
        out = f's3://{self.prefix}/out'
        self._make_ckpts([2, 4], partial=[1, 6])
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1, remote_save_total_limit=-1)
        self.assertEqual(self._remote_ckpts(), [2, 4, 6])  # earlier partial 1 cleaned, in-flight 6 kept
        rotate_checkpoints(out, f'{out}/checkpoint-4', save_total_limit=1)
        self.assertEqual(self._remote_ckpts(), [4, 6])

    # ------------------------------------------------------------------ background upload + seal
    def _writer(self):
        from twinkle.model.base import TrainableModel as TwinkleModel

        class _Writer:
            _async_write_executor = None
            _async_write_future = None
            _pending_write_leases = None

        for name in ('submit_async_write', '_join_async_save', '_defer_lease_seal', '_async_save_executor',
                     'shutdown_async_saves'):
            setattr(_Writer, name, getattr(TwinkleModel, name))
        return _Writer()

    def _lease_with_files(self, step):
        lease = st.S3Storage().write_lease(f's3://{self.prefix}/out/checkpoint-{step}',
                                           markers=('trainer_state.json', ))
        for name in ('w.bin', 'trainer_state.json'):
            with open(os.path.join(lease.path, name), 'w') as f:
                f.write(name)
        return lease

    def test_background_upload_seals_at_next_join(self):
        writer = self._writer()
        rotated = []
        lease = self._lease_with_files(1)
        lease.rotate = lambda: rotated.append(1)
        writer.submit_async_write(lease.flush_files)
        writer._defer_lease_seal(lease)
        writer._async_write_future.result()  # the upload itself ran in the background ...
        self.assertTrue(self.fs.exists(f'{self.prefix}/out/checkpoint-1/w.bin'))
        self.assertFalse(self.fs.exists(f'{self.prefix}/out/checkpoint-1/trainer_state.json'))  # ... not sealed yet
        self.assertEqual(rotated, [])
        writer._join_async_save()
        self.fs.invalidate_cache()
        self.assertTrue(self.fs.exists(f'{self.prefix}/out/checkpoint-1/trainer_state.json'))
        self.assertEqual(rotated, [1])
        self.assertFalse(os.path.exists(lease.path))
        writer.shutdown_async_saves()

    def test_failed_background_upload_is_never_sealed(self):
        writer = self._writer()
        lease = self._lease_with_files(2)

        def failing_flush():
            lease.storage._fs.pipe(f'{self.prefix}/out/checkpoint-2/w.bin', b'half')
            raise OSError('network')

        writer.submit_async_write(failing_flush)
        writer._defer_lease_seal(lease)
        with self.assertRaises(OSError):
            writer._join_async_save()
        self.fs.invalidate_cache()
        # A failed save is never sealed: no completion marker reaches the bucket, so a resume refuses the
        # directory and the next rotation sweeps it (the shared target itself is not deleted on abort).
        self.assertFalse(self.fs.exists(f'{self.prefix}/out/checkpoint-2/trainer_state.json'))
        self.assertFalse(os.path.exists(lease.path))
        writer.shutdown_async_saves()


# ---------------------------------------------------------------------- node-local reader (gloo, CPU)
def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _reader_worker(rank, world, local_world, port, mode, out_dir, n_rows, drop_last=False, passes=1):
    import numpy as np
    import torch.distributed as dist
    from torch.utils.data import IterableDataset

    from twinkle import DeviceMesh
    from twinkle.dataloader import DataLoader

    os.environ.update({'RANK': str(rank), 'WORLD_SIZE': str(world), 'LOCAL_WORLD_SIZE': str(local_world),
                       'LOCAL_RANK': str(rank % local_world), 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    dist.init_process_group('gloo', rank=rank, world_size=world)

    class Rows(IterableDataset):

        def __iter__(self):
            for i in range(n_rows):
                yield {'id': i}

    import twinkle
    mesh = DeviceMesh(device_type='cpu', mesh=np.arange(world), mesh_dim_names=('dp', ))
    twinkle.initialize(mode='local', nproc_per_node=local_world, global_device_mesh=mesh)
    loader = DataLoader(Rows(), batch_size=8, device_mesh=mesh, node_local_reader=(mode == 'node'),
                        collate_fn=lambda rows: [r['id'] for r in rows], num_workers=0, drop_last=drop_last)
    batches = []
    for _ in range(passes):
        batches.append([batch for batch in loader])
        # end-of-pass bookkeeping must match the per-rank path: next epoch, offset reset
        batches.append({'epoch': loader._epoch, 'consumed_in_pass': loader._consumed_in_pass})
    if passes == 1:
        batches = batches[0]
    with open(os.path.join(out_dir, f'{mode}-{rank}.json'), 'w') as f:
        json.dump(batches, f)
    dist.barrier()
    dist.destroy_process_group()


class TestNodeLocalReader(unittest.TestCase):

    def _run(self, mode, world, local_world, n_rows, drop_last=False, passes=1):
        import torch.multiprocessing as mp
        out = tempfile.mkdtemp()
        try:
            mp.spawn(_reader_worker, args=(world, local_world, _free_port(), mode, out, n_rows, drop_last, passes),
                     nprocs=world, join=True)
            return [json.load(open(os.path.join(out, f'{mode}-{r}.json'))) for r in range(world)]
        finally:
            shutil.rmtree(out)

    def test_same_batches_as_per_rank_reading(self):
        for world, local_world in [(2, 2), (4, 2)]:  # one node, and two "nodes" of two ranks
            per_rank = self._run('rank', world, local_world, n_rows=43)
            node = self._run('node', world, local_world, n_rows=43)
            self.assertEqual(node, per_rank, f'world={world} local_world={local_world}')
            self.assertEqual(len({len(b) for b in node}), 1)  # every rank sees the same number of batches
            ids = sorted(i for batches in node for batch in batches for i in batch)
            self.assertEqual(len(ids), len(set(ids)))  # no row delivered twice

    def test_drop_last_and_epochs_match_per_rank_reading(self):
        # 43 rows at width 8 leave a 3-row tail: drop_last drops it on both paths; a second pass must
        # advance the epoch and restart the in-pass offset exactly like the per-rank path
        per_rank = self._run('rank', 2, 2, n_rows=43, drop_last=True, passes=2)
        node = self._run('node', 2, 2, n_rows=43, drop_last=True, passes=2)
        self.assertEqual(node, per_rank)
        self.assertEqual(node[0][1], {'epoch': 1, 'consumed_in_pass': 0})
        self.assertEqual(node[0][3], {'epoch': 2, 'consumed_in_pass': 0})
        self.assertEqual(sum(len(b) for b in node[0][0]) + sum(len(b) for b in node[1][0]), 40)  # tail dropped

    def test_disabled_by_env(self):
        loader = mock.MagicMock()
        from twinkle.dataloader.dataloader import DataLoader
        with mock.patch.dict(os.environ, {'TWINKLE_STREAMING_NODE_READER': '0', 'LOCAL_WORLD_SIZE': '8'}):
            loader.node_local_reader = True
            self.assertFalse(DataLoader._node_reader_active.__wrapped__(loader)
                             if hasattr(DataLoader._node_reader_active, '__wrapped__')
                             else DataLoader._node_reader_active(loader))


if __name__ == '__main__':
    unittest.main()

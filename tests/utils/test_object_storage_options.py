# Copyright (c) ModelScope Contributors. All rights reserved.
"""Object storage settings: the storage config, stale staging cleanup, memory staging and the read cache
(size cap, eviction races)."""
import multiprocessing
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

import json

from twinkle.utils import storage as st


def _hold_lock_and_wait(path, ready, done):
    """Child process: pin a cache entry (shared lock on ``.inuse``) or own a staging dir, then wait."""
    import fcntl
    if path.endswith('.inuse'):
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_SH)
    else:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    ready.set()
    done.wait(30)
    os.close(fd)


def _cleanup_in_lockstep(root, barrier, result):
    """Child process: a rank starting up, cleaning stale staging at the same moment as its peers."""
    barrier.wait(30)
    try:
        result.put(('ok', st._cleanup_stale_staging(root)))
    except BaseException as e:  # noqa: BLE001
        result.put(('error', repr(e)))


class TestStorageConfig(unittest.TestCase):

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {})
        self.env.start()
        for key in ('TWINKLE_STORAGE_CONFIG', 'TWINKLE_STORAGE_MAX_CONCURRENCY'):
            os.environ.pop(key, None)

    def tearDown(self):
        self.env.stop()

    def test_options_merge_with_fsspec_config_and_region(self):
        import fsspec.config
        fsspec_conf = {'s3': {'client_kwargs': {'endpoint_url': 'http://cfg', 'verify': False}}}
        config = st.StorageConfig(
            region='eu-west-1',
            options={
                'client_kwargs': {
                    'endpoint_url': 'http://opt',
                    'region_name': 'x'
                },
                'max_concurrency': 4,
                'default_block_size': 1048576
            })
        with mock.patch.dict(fsspec.config.conf, fsspec_conf):
            opts = config.fs_options('s3://')
        self.assertEqual(opts['client_kwargs'], {
            'endpoint_url': 'http://opt',
            'verify': False,
            'region_name': 'eu-west-1'
        })
        self.assertEqual(opts['max_concurrency'], 4)  # the option beats TWINKLE_STORAGE_MAX_CONCURRENCY
        self.assertEqual(opts['default_block_size'], 1048576)

    def test_defaults_and_inheritance_through_the_environment(self):
        self.assertEqual(st.get_config(), st.StorageConfig())
        config = st.StorageConfig(options={'anon': True}, upload_mode='background', staging='memory')
        st.configure(config)
        self.assertEqual(st.get_config(), config)  # what a spawned worker reads back
        st.configure(st.StorageConfig(upload_mode='background'))  # a new config replaces the old one whole
        self.assertEqual(st.get_config().staging, 'disk')

    def test_rejects_unknown_values(self):
        for kwargs in ({'upload_mode': 'later'}, {'staging': 'gpu'}, {'options': '[1]'}):
            with self.assertRaises(ValueError):
                st.StorageConfig(**kwargs)


class TestStagingCleanup(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _staging(self, name):
        path = os.path.join(self.root, f'{st._STAGING_PREFIX}{name}')
        os.makedirs(path)
        with open(os.path.join(path, 'model.safetensors'), 'w') as f:
            f.write('x')
        return path

    def test_removes_only_unowned_dirs(self):
        crashed = self._staging('crashed')
        live = self._staging('live')
        other = os.path.join(self.root, 'not-staging')
        os.makedirs(other)
        ctx = multiprocessing.get_context('spawn')
        ready, done = ctx.Event(), ctx.Event()
        owner = ctx.Process(target=_hold_lock_and_wait, args=(live, ready, done))
        owner.start()
        try:
            self.assertTrue(ready.wait(30))
            removed = st._cleanup_stale_staging(self.root)
        finally:
            done.set()
            owner.join()
        self.assertEqual(removed, [crashed])
        self.assertFalse(os.path.exists(crashed))
        self.assertTrue(os.path.isdir(live) and os.path.isdir(other))

    def test_concurrent_cleanups_do_not_race(self):
        # Every rank cleans stale staging when it first saves; ranks start together, so several cleanups run
        # over the same crashed dirs at once. Each dir must be removed once, and no cleanup may raise.
        crashed = [self._staging(f'crashed-{i}') for i in range(200)]
        ctx = multiprocessing.get_context('spawn')
        barrier, result = ctx.Barrier(4), ctx.Queue()
        ranks = [ctx.Process(target=_cleanup_in_lockstep, args=(self.root, barrier, result)) for _ in range(4)]
        for rank in ranks:
            rank.start()
        outcomes = [result.get(timeout=60) for _ in ranks]
        for rank in ranks:
            rank.join(30)
        self.assertEqual([kind for kind, _ in outcomes], ['ok'] * 4, outcomes)
        removed = [path for _, paths in outcomes for path in paths]
        self.assertEqual(sorted(removed), sorted(crashed))  # each one exactly once
        self.assertEqual(os.listdir(self.root), [])

    def test_cleanup_leaves_other_versions_staging_alone(self):
        # An older twinkle locks a sibling .lock file instead of the dir: its live dirs must not look stale.
        other = os.path.join(self.root, 'twinkle-remote-save-abc123')
        os.makedirs(other)
        open(f'{other}.lock', 'w').close()
        self.assertEqual(st._cleanup_stale_staging(self.root), [])
        self.assertTrue(os.path.isdir(other))

    def test_a_staging_dir_that_cannot_be_locked_is_refused(self):
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': self.root}), \
                mock.patch.object(st, '_try_flock', return_value=False), \
                mock.patch.object(st, '_staging_cleaned', {self.root}):
            with self.assertRaisesRegex(OSError, 'Cannot flock'):
                st.S3Storage().write_lease('s3://b/out/checkpoint-1')
        self.assertEqual(os.listdir(self.root), [])

    def test_lease_owns_its_staging_dir_until_discarded(self):
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': self.root}):
            lease = st.S3Storage().write_lease('s3://b/out/checkpoint-1', collective=False)
            self.assertTrue(lease.path.startswith(os.path.join(self.root, st._STAGING_PREFIX)))
            self.assertEqual(st._cleanup_stale_staging(self.root), [])  # this process still owns it
            lease.discard()
        self.assertEqual(os.listdir(self.root), [])


class TestMemoryStaging(unittest.TestCase):

    def test_memory_lease_stages_under_the_tmpfs_root(self):
        tmp = tempfile.mkdtemp()
        try:
            dirs = {'TWINKLE_MEMORY_STAGING_DIR': f'{tmp}/shm', 'TWINKLE_REMOTE_STAGING_DIR': f'{tmp}/disk'}
            with mock.patch.dict(os.environ, dirs):
                st.configure(st.StorageConfig(staging='memory'))
                mem = st.S3Storage().write_lease('s3://b/out/checkpoint-1', collective=False)
                st.configure(st.StorageConfig(staging='disk'))
                disk = st.S3Storage().write_lease('s3://b/out/checkpoint-2', collective=False)
                self.assertTrue(mem.path.startswith(f'{tmp}/shm/') and disk.path.startswith(f'{tmp}/disk/'))
                mem.discard()
                disk.discard()
                self.assertEqual(os.listdir(f'{tmp}/shm'), [])
                local = st.LocalDiskStorage().write_lease(f'{tmp}/out/checkpoint-3')
                self.assertEqual(local.path, f'{tmp}/out/checkpoint-3')  # local output: nothing to stage
        finally:
            shutil.rmtree(tmp)

    def test_default_root_is_dev_shm(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop('TWINKLE_MEMORY_STAGING_DIR', None)
            if os.path.isdir('/dev/shm'):
                self.assertEqual(st._staging_root(memory=True), '/dev/shm/twinkle-staging')


class TestCacheLimit(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': self.root})
        self.env.start()
        self._pins = dict(st.RemoteCache._pins)
        st.RemoteCache._pins.clear()

    def tearDown(self):
        for fd, _ in st.RemoteCache._pins.values():
            os.close(fd)
        st.RemoteCache._pins.clear()
        st.RemoteCache._pins.update(self._pins)
        self.env.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def _entry(self, name, mib, used, leaf='tree'):
        import hashlib
        path = os.path.join(self.root, f's3-{hashlib.sha1(name.encode()).hexdigest()}')  # a real entry name
        os.makedirs(os.path.join(path, leaf))
        with open(os.path.join(path, leaf, 'blob'), 'wb') as f:
            f.write(b'\0' * (mib * 2**20))
        with open(os.path.join(path, '.last_used'), 'w') as f:
            f.write('')
        os.utime(os.path.join(path, '.last_used'), (used, used))
        return path

    def test_evicts_least_recently_used_unpinned_entries(self):
        now = time.time()
        oldest = self._entry('oldest', 4, now - 400)
        pinned = self._entry('pinned', 4, now - 300)
        logs = self._entry('logs', 4, now - 200, leaf='runlevel')
        newer = self._entry('newer', 4, now - 100)
        current = self._entry('current', 1, now)
        features = os.path.join(self.root, 'stream-features')  # not a URL entry: never evicted
        os.makedirs(features)
        with open(os.path.join(features, 'schema.json'), 'w') as f:
            f.write('{}')
        ctx = multiprocessing.get_context('spawn')
        ready, done = ctx.Event(), ctx.Event()
        other_job = ctx.Process(target=_hold_lock_and_wait, args=(os.path.join(pinned, '.inuse'), ready, done))
        other_job.start()
        try:
            self.assertTrue(ready.wait(30))
            # 17 MiB cached + 4 MiB incoming against a 14 MiB cap: needs 7 MiB, so `oldest` and then
            # `newer` go (the pinned entry and the run logs are skipped).
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': str(14 / 1024)}):
                st.RemoteCache().make_room(current, 4 * 2**20)
        finally:
            done.set()
            other_job.join()
        self.assertFalse(os.path.exists(oldest))
        self.assertFalse(os.path.exists(newer))
        self.assertTrue(os.path.exists(pinned) and os.path.exists(logs) and os.path.exists(current))
        self.assertTrue(os.path.exists(os.path.join(features, 'schema.json')))

    def test_no_limit_by_default_and_own_pins_survive(self):
        old = self._entry('mine', 4, time.time() - 1000)
        st.RemoteCache().make_room(self._entry('cur', 1, time.time()), 100 * 2**30)  # no cap set: nothing happens
        self.assertTrue(os.path.exists(old))
        st.RemoteCache().pin(old)  # this process loaded from it
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': '0.001'}):
            st.RemoteCache().make_room(self._entry('cur2', 1, time.time()), 2**20)  # over the cap, but `mine` is pinned
        self.assertTrue(os.path.exists(old))



def _hold_root_lock(root, seconds, ready):
    """Child process: a reader in the middle of pinning / downloading (shared root lock)."""
    import fcntl
    fd = os.open(os.path.join(root, '.evict.lock'), os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_SH)
    ready.set()
    time.sleep(seconds)
    os.close(fd)


class TestCacheRaces(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': self.root})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def test_eviction_waits_for_readers_mid_download(self):
        import hashlib
        victim = os.path.join(self.root, f's3-{hashlib.sha1(b"v").hexdigest()}')
        os.makedirs(f'{victim}/tree')
        with open(f'{victim}/tree/blob', 'wb') as f:
            f.write(b'\0' * 2**20)
        ctx = multiprocessing.get_context('spawn')
        ready = ctx.Event()
        reader = ctx.Process(target=_hold_root_lock, args=(self.root, 2.0, ready))
        reader.start()
        try:
            self.assertTrue(ready.wait(30))
            start = time.time()
            with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': '0.0001'}):
                st.RemoteCache().make_room(os.path.join(self.root, 's3-' + '0' * 40), 2**20)
            self.assertGreater(time.time() - start, 1.0)  # blocked until the reader released the root lock
        finally:
            reader.join()
        self.assertFalse(os.path.exists(victim))

    def test_pending_bytes_skip_current_objects(self):
        remote_cache = st.RemoteCache()
        cache = os.path.join(self.root, 'entry', 'tree')
        os.makedirs(f'{cache}.stamps')
        os.makedirs(cache)
        info = {'ETag': '"abc"', 'size': 7}
        with open(f'{cache}/a', 'w') as f:
            f.write('cached!')
        with open(f'{cache}.stamps/a', 'w') as f:
            f.write(remote_cache.object_stamp(info))
        items = [('b/a', info, 'a'), ('b/c', {'ETag': '"d"', 'size': 5}, 'c')]
        self.assertEqual(remote_cache.pending_bytes(items, cache), 5)  # only the uncached object counts

    def test_failed_range_returned_as_an_exception_is_raised(self):
        # fsspec <= 2026.2 ignores on_error and *returns* a failed range as its exception object.
        fs = mock.MagicMock()
        fs.cat_ranges.return_value = [b'\0' * 32, PermissionError('AccessDenied')]
        with self.assertRaisesRegex(PermissionError, 'AccessDenied'):
            st.RemoteCache.get_ranges(fs, 'b/x', 64, os.path.join(self.root, 'x.part'), 32)

    def test_failed_range_raised_by_the_filesystem_propagates(self):
        fs = mock.MagicMock()
        fs.cat_ranges.side_effect = PermissionError('AccessDenied')
        with self.assertRaisesRegex(PermissionError, 'AccessDenied'):
            st.RemoteCache.get_ranges(fs, 'b/x', 64, os.path.join(self.root, 'x.part'), 32)

    # -- the per-entry lock, pins, partial transfers, recorded sizes -----------------------------------
    def _cache(self):
        cache = st.RemoteCache(self.root)
        saved = dict(st.RemoteCache._pins)
        st.RemoteCache._pins.clear()

        def restore():
            for fd, _ in st.RemoteCache._pins.values():
                os.close(fd)
            st.RemoteCache._pins.clear()
            st.RemoteCache._pins.update(saved)

        self.addCleanup(restore)
        return cache

    def _key(self, name):
        import hashlib
        return f's3-{hashlib.sha1(name.encode()).hexdigest()}'

    def test_listing_runs_under_the_entry_lock(self):
        import fcntl
        cache, key = self._cache(), self._key('listed')
        held = []

        def list_items():
            fd = os.open(os.path.join(self.root, f'{key}.tree.lock'), os.O_RDWR)
            try:
                held.append(not st._try_flock(fd))  # another fd cannot take it: the fetch holds it
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            return [], {}

        cache.fetch(mock.MagicMock(), key, 'tree', list_items)
        self.assertEqual(held, [True])

    def test_failed_fetch_releases_its_pin(self):
        cache, key = self._cache(), self._key('failed')
        entry = cache.entry(key)

        def list_items():
            raise OSError('listing failed')

        with self.assertRaisesRegex(OSError, 'listing failed'):
            cache.fetch(mock.MagicMock(), key, 'tree', list_items)
        self.assertNotIn(entry, st.RemoteCache._pins)
        fd = os.open(os.path.join(entry, '.inuse'), os.O_RDWR)
        try:
            self.assertTrue(st._try_flock(fd))  # evictable again: no pin is left behind
        finally:
            os.close(fd)

    def test_pins_are_reference_counted(self):
        cache, entry = self._cache(), os.path.join(self.root, self._key('counted'))
        with cache._lock(exclusive=False):
            cache.pin(entry)
            cache.pin(entry)
        cache.unpin(entry)
        self.assertIn(entry, st.RemoteCache._pins)  # one reference still holds it
        cache.unpin(entry)
        self.assertNotIn(entry, st.RemoteCache._pins)

    def test_prune_spares_files_another_process_still_pins(self):
        cache, key = self._cache(), self._key('shared')
        entry = cache.entry(key)
        stale = os.path.join(entry, 'tree', 'old-shard.bin')
        os.makedirs(os.path.dirname(stale))
        with open(stale, 'w') as f:
            f.write('read by a live job')
        ctx = multiprocessing.get_context('spawn')
        ready, done = ctx.Event(), ctx.Event()
        reader = ctx.Process(target=_hold_lock_and_wait, args=(os.path.join(entry, '.inuse'), ready, done))
        reader.start()
        try:
            self.assertTrue(ready.wait(30))
            cache.fetch(mock.MagicMock(), key, 'tree', lambda: ([], {}))  # the remote no longer holds it
            self.assertTrue(os.path.exists(stale))  # the live reader may still open it
        finally:
            done.set()
            reader.join()
        cache.fetch(mock.MagicMock(), key, 'tree', lambda: ([], {}))
        self.assertFalse(os.path.exists(stale))  # no one else uses the entry: pruned

    def test_failed_batch_keeps_the_objects_it_completed(self):
        cache = self._cache()
        tree = os.path.join(self.root, 'entry', 'tree')
        os.makedirs(tree)
        items = [('b/a', {'ETag': '"a"', 'size': 3}, 'a'), ('b/c', {'ETag': '"c"', 'size': 3}, 'c')]
        fs = mock.MagicMock()

        def get(rpaths, lpaths, **kwargs):
            with open(lpaths[0], 'wb') as f:
                f.write(b'aaa')  # the first object completes ...
            with open(lpaths[1], 'wb') as f:
                f.write(b'c')  # ... the second is cut off
            raise OSError('connection reset')

        fs.get.side_effect = get
        with self.assertRaisesRegex(OSError, 'connection reset'):
            cache.materialize(fs, items, tree)
        self.assertEqual(cache.pending_bytes(items, tree), 3)  # only the cut-off object is left to fetch
        with open(os.path.join(tree, 'a'), 'rb') as f:
            self.assertEqual(f.read(), b'aaa')
        leftovers = [n for _, _, names in os.walk(f'{tree}.stamps') for n in names if n.endswith('.part')]
        self.assertEqual(leftovers, [])

    def test_a_crashed_transfers_part_files_are_dropped(self):
        cache, key = self._cache(), self._key('crashed-transfer')
        stamps = os.path.join(cache.entry(key), 'tree.stamps')
        os.makedirs(stamps)
        part = os.path.join(stamps, 'model.safetensors.4242.part')
        with open(part, 'wb') as f:
            f.write(b'\0' * 1024)
        cache.fetch(mock.MagicMock(), key, 'tree', lambda: ([], {}))
        self.assertFalse(os.path.exists(part))

    def test_eviction_reads_recorded_sizes(self):
        cache, key = self._cache(), self._key('recorded')
        old = cache.entry(key)
        os.makedirs(old)
        with open(os.path.join(old, '.size'), 'w') as f:
            f.write(str(8 * 2**20))  # recorded by the read that filled it
        with mock.patch.object(st, '_tree_size', side_effect=AssertionError('walked a recorded entry')), \
                mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': str(4 / 1024)}):
            cache.make_room(os.path.join(self.root, self._key('current')), 2**20)
        self.assertFalse(os.path.exists(old))


try:
    import s3fs as _s3fs
    from moto.server import ThreadedMotoServer as _Moto
except ImportError:  # pragma: no cover
    _Moto = None


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestFilteredReadFreshness(unittest.TestCase):

    def test_filtered_read_drops_stale_excluded_files(self):
        server = _Moto(ip_address='127.0.0.1', port=0)
        server.start()
        host, port = server.get_host_and_port()
        tmp = tempfile.mkdtemp()
        env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
               'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache'}
        try:
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                fs = _s3fs.S3FileSystem()
                fs.mkdir('fresh')
                fs.pipe({'fresh/ck/model.safetensors': b'w1', 'fresh/ck/optimizer.pt': b'o1',
                         'fresh/ck/keep.pt': b'k1'})
                local = st.to_local('s3://fresh/ck')  # full read: everything cached
                fs.pipe({'fresh/ck/model.safetensors': b'w2', 'fresh/ck/optimizer.pt': b'o2-resaved'})
                _s3fs.S3FileSystem.clear_instance_cache()
                local = st.to_local('s3://fresh/ck', ignore_patterns=['*.pt'])  # weights-only re-read
                with open(f'{local}/model.safetensors', 'rb') as f:
                    self.assertEqual(f.read(), b'w2')
                self.assertFalse(os.path.exists(f'{local}/optimizer.pt'))  # stale: the bucket copy changed
                self.assertTrue(os.path.exists(f'{local}/keep.pt'))  # excluded but still current: kept
        finally:
            server.stop()
            shutil.rmtree(tmp, ignore_errors=True)



def _to_local_and_exit(env, url, hold, ready, done):
    """Child process: a job that loads ``url`` from the cache; with ``hold`` it stays alive (pinned)."""
    os.environ.update(env)
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    st.to_local(url)
    ready.set()
    if hold:
        done.wait(60)


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestEvictionEndToEnd(unittest.TestCase):
    """Real to_local downloads in separate processes: finished jobs' entries are evicted, live ones are not."""

    def test_lru_eviction_through_to_local(self):
        import hashlib
        server = _Moto(ip_address='127.0.0.1', port=0)
        server.start()
        host, port = server.get_host_and_port()
        tmp = tempfile.mkdtemp()
        env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
               'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache',
               'TWINKLE_REMOTE_CACHE_MAX_GB': str(5 / 1024)}  # 5 MiB: room for two 2 MiB models, not three
        ctx = multiprocessing.get_context('spawn')
        try:
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                fs = _s3fs.S3FileSystem()
                fs.mkdir('evict')
                for name in ('a', 'b', 'c'):
                    fs.pipe(f'evict/{name}/model.safetensors', bytes(2 * 2**20))

            with mock.patch.dict(os.environ, env):
                endpoint = st.S3Storage()._endpoint()  # the cache key covers the endpoint too

            def entry(name):
                key = hashlib.sha1(f'{endpoint}/s3://evict/{name}'.encode()).hexdigest()
                return f'{tmp}/cache/s3-{key}'

            done = ctx.Event()
            # job 1 loads `a` and exits (unpinned); job 2 loads `c` and keeps running (pinned)
            for name, hold in (('a', False), ('c', True)):
                ready = ctx.Event()
                proc = ctx.Process(target=_to_local_and_exit, args=(env, f's3://evict/{name}', hold, ready, done))
                proc.start()
                self.assertTrue(ready.wait(60))
                if not hold:
                    proc.join()
                    finished = proc
                else:
                    live = proc
            time.sleep(0.1)
            os.utime(f'{entry("c")}/.last_used', (time.time() - 50, time.time() - 50))  # c is even older than a
            # job 3 needs room for `b`: the oldest entry, `c`, is in use, so the finished job's `a` goes
            ready = ctx.Event()
            third = ctx.Process(target=_to_local_and_exit, args=(env, 's3://evict/b', False, ready, done))
            third.start()
            self.assertTrue(ready.wait(60))
            third.join()
            self.assertEqual(finished.exitcode, 0)
            self.assertEqual(third.exitcode, 0)
            self.assertFalse(os.path.exists(entry('a')), 'the finished job\'s entry should have been evicted')
            self.assertTrue(os.path.exists(f'{entry("c")}/tree/model.safetensors'), 'a live job\'s entry was evicted')
            self.assertTrue(os.path.exists(f'{entry("b")}/tree/model.safetensors'))
        finally:
            done.set()
            live.join(30)
            server.stop()
            shutil.rmtree(tmp, ignore_errors=True)


def _resume_while_evicted(env, url, checked):
    """Child process: a resume whose cache check pauses between seeing the cached files and reading their stamp."""
    os.environ.update(env)
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    original = st.RemoteCache.is_current
    paused = []

    def slow_is_current(target, stamp_file, stamp):
        if not paused and os.path.exists(target) and os.path.exists(stamp_file):
            paused.append(True)
            checked.set()
            time.sleep(2.0)  # an evictor in another process gets its chance here
            with open(stamp_file) as f:
                return f.read() == stamp
        return original(target, stamp_file, stamp)

    st.RemoteCache.is_current = staticmethod(slow_is_current)
    local = st.to_local(url)
    with open(os.path.join(local, 'model.safetensors'), 'rb') as f:
        assert len(f.read()) == 2 * 2**20


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestResumeRacesEviction(unittest.TestCase):
    """A resume checking its cached files must not lose them to another process's eviction mid-check."""

    def test_cached_entry_survives_eviction_during_the_size_check(self):
        import hashlib
        server = _Moto(ip_address='127.0.0.1', port=0)
        server.start()
        host, port = server.get_host_and_port()
        tmp = tempfile.mkdtemp()
        env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
               'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache',
               'TWINKLE_REMOTE_CACHE_MAX_GB': str(3 / 1024)}  # 3 MiB: the cached 2 MiB checkpoint + 2 MiB do not fit
        ctx = multiprocessing.get_context('spawn')
        url = 's3://race/ck'
        try:
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                fs = _s3fs.S3FileSystem()
                fs.mkdir('race')
                fs.pipe({'race/ck/model.safetensors': bytes(2 * 2**20), 'race/ck/trainer_state.json': b'{}'})
                endpoint = st.S3Storage()._endpoint()
            entry = f'{tmp}/cache/s3-{hashlib.sha1(f"{endpoint}/{url}".encode()).hexdigest()}'
            # an earlier job cached the checkpoint and exited: the entry is unpinned and evictable
            ready, done = ctx.Event(), ctx.Event()
            first = ctx.Process(target=_to_local_and_exit, args=(env, url, False, ready, done))
            first.start()
            first.join(60)
            self.assertEqual(first.exitcode, 0)
            self.assertTrue(os.path.exists(f'{entry}/tree/model.safetensors'))

            checked = ctx.Event()
            resume = ctx.Process(target=_resume_while_evicted, args=(env, url, checked))
            resume.start()
            self.assertTrue(checked.wait(60))
            # another job on the node needs room while the resume is between its checks
            with mock.patch.dict(os.environ, env):
                st.RemoteCache().make_room(f'{tmp}/cache/s3-' + '0' * 40, 2 * 2**20)
            resume.join(60)
            self.assertEqual(resume.exitcode, 0, 'the resume failed: its cache entry was evicted mid-check')
            self.assertTrue(os.path.exists(f'{entry}/tree/model.safetensors'), 'a live resume\'s entry was evicted')
        finally:
            server.stop()
            shutil.rmtree(tmp, ignore_errors=True)



def _seal_on_rank(rank, port, env, url, result):
    """Child process: one of two gloo ranks sealing the same save; rank 0's rotation fails."""
    import torch.distributed as dist
    os.environ.update(env)
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    dist.init_process_group('gloo', rank=rank, world_size=2)
    try:
        lease = st.S3Storage().write_lease(url, markers=('trainer_state.json', ) if rank == 0 else ())
        with open(os.path.join(lease.path, f'shard-{rank}.bin'), 'w') as f:
            f.write('x')
        if rank == 0:
            with open(os.path.join(lease.path, 'trainer_state.json'), 'w') as f:
                f.write('{}')

            def failing_rotation():
                raise OSError('rotation failed')

            lease.rotate = failing_rotation
        try:
            lease.commit()
            result.put((rank, 'sealed'))
        except BaseException as e:  # noqa: BLE001
            result.put((rank, type(e).__name__))
    finally:
        dist.destroy_process_group()


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestSealAcrossRanks(unittest.TestCase):

    def test_a_failure_after_the_markers_raises_on_every_rank(self):
        import socket
        server = _Moto(ip_address='127.0.0.1', port=0)
        server.start()
        host, port = server.get_host_and_port()
        tmp = tempfile.mkdtemp()
        env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
               'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_STAGING_DIR': f'{tmp}/stage'}
        try:
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                _s3fs.S3FileSystem().mkdir('ranks')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                dist_port = sock.getsockname()[1]
            ctx = multiprocessing.get_context('spawn')
            result = ctx.Queue()
            ranks = [ctx.Process(target=_seal_on_rank, args=(r, dist_port, env, 's3://ranks/out/checkpoint-1', result))
                     for r in range(2)]
            for rank in ranks:
                rank.start()
            outcomes = dict(result.get(timeout=120) for _ in ranks)
            for rank in ranks:
                rank.join(30)
            # Rank 1 has nothing left to do after the markers, but must not move on while rank 0 failed.
            self.assertEqual(outcomes, {0: 'OSError', 1: 'RuntimeError'})
        finally:
            server.stop()
            shutil.rmtree(tmp, ignore_errors=True)



def _stage_on_rank(rank, port, root, result):
    """Child process: one of two gloo ranks starting a save; rank 1 cannot lock its staging dir."""
    import torch.distributed as dist
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port), 'TWINKLE_REMOTE_STAGING_DIR': root})
    dist.init_process_group('gloo', rank=rank, world_size=2)
    try:
        st._FsspecStorage._fs = mock.MagicMock()  # rank 0 marks the save in progress: no real bucket here
        if rank == 1:
            st._try_flock = lambda fd, exclusive=True: False
        try:
            st.S3Storage().write_lease('s3://b/out/checkpoint-1')
            result.put((rank, 'staged'))
        except BaseException as e:  # noqa: BLE001
            result.put((rank, type(e).__name__))
    finally:
        dist.destroy_process_group()


class TestStagingAcrossRanks(unittest.TestCase):

    def test_a_rank_that_cannot_stage_fails_every_rank(self):
        import socket
        root = tempfile.mkdtemp()
        try:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            ctx = multiprocessing.get_context('spawn')
            result = ctx.Queue()
            ranks = [ctx.Process(target=_stage_on_rank, args=(r, port, root, result)) for r in range(2)]
            for rank in ranks:
                rank.start()
            outcomes = dict(result.get(timeout=120) for _ in ranks)
            for rank in ranks:
                rank.join(30)
            # Rank 0 staged fine, but must not go on into a seal that rank 1 never reaches.
            self.assertEqual(outcomes, {0: 'RuntimeError', 1: 'OSError'})
            self.assertEqual([n for n in os.listdir(root) if n.startswith(st._STAGING_PREFIX)], [])
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestModelTeardown(unittest.TestCase):

    def test_collection_never_seals(self):
        from concurrent.futures import ThreadPoolExecutor

        from twinkle.model.base import TrainableModel

        class _Bare(TrainableModel):
            pass

        _Bare.__abstractmethods__ = frozenset()
        model = _Bare.__new__(_Bare)
        lease = mock.MagicMock()
        model._async_write_executor = ThreadPoolExecutor(max_workers=1)
        model._pending_write_leases = [lease]
        import torch.distributed as dist
        with mock.patch.object(st.Storage, 'seal_uploads') as seal_uploads, \
                mock.patch('twinkle.model.base._logger') as logger, \
                mock.patch.object(dist, 'is_initialized', return_value=True), \
                mock.patch.object(dist, 'get_world_size', return_value=2):  # a multi-rank job
            model.__del__()
        lease.seal.assert_not_called()  # a seal is a collective: never from garbage collection
        seal_uploads.assert_not_called()
        self.assertIn('not sealed', logger.warning.call_args.args[0])
        self.assertIsNone(model._async_write_executor)



class TestCacheCapLocking(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.cache = st.RemoteCache(self.root)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _entry(self, name, mib, used):
        import hashlib
        path = os.path.join(self.root, f's3-{hashlib.sha1(name.encode()).hexdigest()}')
        os.makedirs(os.path.join(path, 'tree'))
        with open(os.path.join(path, 'tree', 'blob'), 'wb') as f:
            f.truncate(mib * 2**20)
        with open(os.path.join(path, '.last_used'), 'w') as f:
            f.write('')
        os.utime(os.path.join(path, '.last_used'), (used, used))
        open(f'{path}.tree.lock', 'w').close()
        return path

    def test_a_read_under_the_cap_takes_no_exclusive_lock(self):
        self._entry('a', 1, time.time())
        exclusive = []
        real = self.cache._lock

        def lock(exclusive_):
            exclusive.append(exclusive_)
            return real(exclusive_)

        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': str(100 / 1024)}), \
                mock.patch.object(self.cache, '_lock', side_effect=lock):
            self.cache.make_room(os.path.join(self.root, 's3-' + '0' * 40), 2**20)
        self.assertNotIn(True, exclusive)

    def test_eviction_goes_below_the_watermark_and_keeps_lock_files(self):
        now = time.time()
        old = [self._entry(f'old-{i}', 2, now - 100 + i) for i in range(4)]
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_MAX_GB': str(8 / 1024)}):
            self.cache.make_room(os.path.join(self.root, 's3-' + '0' * 40), 2 * 2**20)
        # 8 MiB cached + 2 incoming against an 8 MiB cap: evict to 90% of the cap (7.2 MiB) minus the incoming 2
        kept = [p for p in old if os.path.exists(p)]
        self.assertEqual(kept, old[-2:])  # the two most recently used stay
        for gone in old[:2]:
            self.assertTrue(os.path.exists(f'{gone}.tree.lock'))  # a reader may hold it while waiting to pin
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith('.evicted-')], [])


class TestSingleProcessTeardown(unittest.TestCase):

    def test_collection_still_seals_without_peers(self):
        from twinkle.model.base import TrainableModel

        class _Bare(TrainableModel):
            pass

        _Bare.__abstractmethods__ = frozenset()
        model = _Bare.__new__(_Bare)
        model._async_write_executor = None
        model._pending_write_leases = [mock.MagicMock()]
        with mock.patch.object(_Bare, 'shutdown_async_saves') as shutdown:
            model.__del__()  # no process group: a seal has no collective to wait for
        shutdown.assert_called_once()



def _resave_on_rank(rank, port, env, url, result):
    """Child process: two gloo ranks re-saving a sealed checkpoint; rank 0 fails on its own before commit."""
    import torch.distributed as dist
    os.environ.update(env)
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    dist.init_process_group('gloo', rank=rank, world_size=2)
    try:
        lease = st.S3Storage().write_lease(url, markers=('trainer_state.json', ) if rank == 0 else ())
        if rank == 0:
            lease.abort()  # what the save guard does on a rank-local failure: no restore with peers around
            result.put((rank, 'aborted'))
        else:
            with open(os.path.join(lease.path, 'rng_state_rank_1.pt'), 'w') as f:
                f.write('NEW')
            lease.flush_files()  # this rank already uploaded its new file
            result.put((rank, 'uploaded'))
    finally:
        dist.destroy_process_group()


class TestLeaseBlock(unittest.TestCase):
    """``with lease:`` scopes one save: a failure before the lease is handed off aborts it, a handed-off
    one is left to the seal that raises on every rank."""

    def test_a_failure_before_commit_aborts_the_lease(self):
        lease = st.WriteLease('/staging', '/target')
        with mock.patch.object(lease, 'abort') as abort, self.assertRaises(OSError):
            with lease:
                raise OSError('disk full')
        abort.assert_called_once_with()

    def test_a_handed_off_lease_is_left_to_its_seal(self):
        lease = st.WriteLease('/staging', '/target')
        lease.handed_off = True  # committed, or queued for a deferred seal
        with mock.patch.object(lease, 'abort') as abort, self.assertRaises(OSError):
            with lease:
                raise OSError('disk full')
        abort.assert_not_called()


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestRankLocalFailure(unittest.TestCase):

    def test_a_rank_local_failure_never_puts_the_old_manifest_back(self):
        import json as _json
        import socket
        server = _Moto(ip_address='127.0.0.1', port=0)
        server.start()
        host, port = server.get_host_and_port()
        tmp = tempfile.mkdtemp()
        env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
               'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_STAGING_DIR': f'{tmp}/stage',
               'TWINKLE_REMOTE_CACHE_DIR': f'{tmp}/cache'}
        url = 's3://resave/out/checkpoint-1'
        try:
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                fs = _s3fs.S3FileSystem()
                fs.mkdir('resave')
                fs.pipe({'resave/out/checkpoint-1/trainer_state.json': b'{}',
                         'resave/out/checkpoint-1/rng_state_rank_1.pt': b'OLD',
                         f'resave/out/checkpoint-1/{st.MANIFEST}': _json.dumps({
                             'version': 1, 'files': {'trainer_state.json': 2, 'rng_state_rank_1.pt': 3}}).encode()})
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                dist_port = sock.getsockname()[1]
            ctx = multiprocessing.get_context('spawn')
            result = ctx.Queue()
            ranks = [ctx.Process(target=_resave_on_rank, args=(r, dist_port, env, url, result)) for r in range(2)]
            for rank in ranks:
                rank.start()
            outcomes = dict(result.get(timeout=120) for _ in ranks)
            for rank in ranks:
                rank.join(30)
            self.assertEqual(outcomes, {0: 'aborted', 1: 'uploaded'})
            with mock.patch.dict(os.environ, env):
                _s3fs.S3FileSystem.clear_instance_cache()
                fs = _s3fs.S3FileSystem()
                self.assertFalse(fs.exists(f'resave/out/checkpoint-1/{st.MANIFEST}'))  # not vouching for a mix
                with self.assertRaisesRegex(FileNotFoundError, 'never finished'):
                    st.to_local(url, require=('trainer_state.json', ))
        finally:
            server.stop()
            shutil.rmtree(tmp, ignore_errors=True)



def _worker_saves(env, url, staged, sealed):
    """Child process (a Ray worker): a background save of ``url``, sealed once the driver wrote its sidecar."""
    os.environ.update(env)
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    st.configure(st.StorageConfig(upload_mode='background'))
    lease = st.S3Storage().write_lease(url, markers=('trainer_state.json', ))
    for name, body in (('model.safetensors', 'weights'), ('trainer_state.json', '{}'), ('args.json', '{"run": 1}')):
        with open(os.path.join(lease.path, name), 'w') as f:
            f.write(body)
    lease.commit()  # queued: unsealed
    staged.set()
    sealed.wait(60)
    st.Storage.seal_uploads()


def _driver_writes_args(env, url, staged, sealed, result):
    """Child process (the Ray driver): writes the checkpoint's own args.json while the worker's save is unsealed."""
    os.environ.update(env)
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    staged.wait(60)
    try:
        with st.write_dir(url) as local:
            with open(os.path.join(local, 'args.json'), 'w') as f:
                f.write('{"run": 1, "model_type": "a longer per-checkpoint record"}')
        result.put('ok')
    except BaseException as e:  # noqa: BLE001
        result.put(repr(e))
    finally:
        sealed.set()


def _fail_on_rank0(rank, port, env, url, result):
    """Child process: two gloo ranks; rank 0's own file write fails after every collective."""
    import torch.distributed as dist
    os.environ.update(env)
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    import s3fs as _fs
    _fs.S3FileSystem.clear_instance_cache()
    from datetime import timedelta
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        lease = st.S3Storage().write_lease(url, markers=('trainer_state.json', ) if rank == 0 else ())
        with open(os.path.join(lease.path, f'shard-{rank}.bin'), 'w') as f:
            f.write('x')
        if rank == 0:
            lease.fail(OSError('tokenizer write failed'))  # what the save guard records
        started = time.monotonic()
        try:
            lease.commit()
            result.put((rank, 'sealed', 0))
        except BaseException as e:  # noqa: BLE001
            result.put((rank, f'{type(e).__name__}: {e}', time.monotonic() - started))
    finally:
        dist.destroy_process_group()


@unittest.skipIf(_Moto is None, 'requires s3fs and moto[server]')
class TestOtherWriters(unittest.TestCase):

    def setUp(self):
        self.server = _Moto(ip_address='127.0.0.1', port=0)
        self.server.start()
        host, port = self.server.get_host_and_port()
        self.tmp = tempfile.mkdtemp()
        self.env = {'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
                    'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'TWINKLE_REMOTE_STAGING_DIR': f'{self.tmp}/stage',
                    'TWINKLE_REMOTE_CACHE_DIR': f'{self.tmp}/cache'}
        with mock.patch.dict(os.environ, self.env):
            _s3fs.S3FileSystem.clear_instance_cache()
            try:
                _s3fs.S3FileSystem().mkdir('writers')
            except FileExistsError:  # moto keeps its buckets process-wide, across servers
                pass

    def tearDown(self):
        self.server.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_driver_writes_into_a_workers_unsealed_save(self):
        url = f's3://writers/{self._testMethodName}/checkpoint-1'
        ctx = multiprocessing.get_context('spawn')
        staged, sealed, result = ctx.Event(), ctx.Event(), ctx.Queue()
        worker = ctx.Process(target=_worker_saves, args=(self.env, url, staged, sealed))
        driver = ctx.Process(target=_driver_writes_args, args=(self.env, url, staged, sealed, result))
        worker.start()
        driver.start()
        self.assertEqual(result.get(timeout=120), 'ok')  # no "being saved by another process"
        driver.join(30)
        worker.join(60)
        self.assertEqual(worker.exitcode, 0)
        with mock.patch.dict(os.environ, self.env):
            _s3fs.S3FileSystem.clear_instance_cache()
            local = st.to_local(url, require=('trainer_state.json', ))  # its manifest has args.json's real size
            with open(os.path.join(local, 'args.json')) as f:
                self.assertIn(json.load(f).get('run'), (1, ))

    def test_a_rank_local_failure_raises_on_every_rank_without_waiting(self):
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        ctx = multiprocessing.get_context('spawn')
        result = ctx.Queue()
        ranks = [ctx.Process(target=_fail_on_rank0, args=(r, port, self.env, f's3://writers/{self._testMethodName}/checkpoint-2', result))
                 for r in range(2)]
        for rank in ranks:
            rank.start()
        outcomes = {r: (kind, waited) for r, kind, waited in (result.get(timeout=120) for _ in ranks)}
        for rank in ranks:
            rank.join(30)
        self.assertEqual(outcomes[0][0], 'OSError: tokenizer write failed')  # rank 0's own failure, raised by the seal
        self.assertTrue(outcomes[1][0].startswith('RuntimeError: Another rank failed'), outcomes[1][0])
        self.assertLess(outcomes[1][1], 10)  # rank 1 learned it at the seal, not after a process-group timeout



def _local_save_on_rank(rank, port, out, result):
    """Child process: two gloo ranks saving to a LOCAL output dir; rank 0's own write fails."""
    import torch.distributed as dist
    from datetime import timedelta
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        lease = st.LocalDiskStorage().write_lease(os.path.join(out, 'checkpoint-1'))
        if rank == 0:
            lease.fail(OSError('tokenizer write failed'))
        started = time.monotonic()
        try:
            lease.commit()
            result.put((rank, 'sealed', 0))
        except BaseException as e:  # noqa: BLE001
            result.put((rank, f'{type(e).__name__}: {e}', time.monotonic() - started))
    finally:
        dist.destroy_process_group()


class TestLocalRankFailure(unittest.TestCase):

    def test_a_rank_local_failure_raises_on_every_rank_locally_too(self):
        import socket
        out = tempfile.mkdtemp()
        try:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            ctx = multiprocessing.get_context('spawn')
            result = ctx.Queue()
            ranks = [ctx.Process(target=_local_save_on_rank, args=(r, port, out, result)) for r in range(2)]
            for rank in ranks:
                rank.start()
            outcomes = {r: (kind, waited) for r, kind, waited in (result.get(timeout=120) for _ in ranks)}
            for rank in ranks:
                rank.join(30)
            self.assertEqual(outcomes[0][0], 'OSError: tokenizer write failed')
            self.assertTrue(outcomes[1][0].startswith('RuntimeError: Another rank failed'), outcomes[1][0])
            self.assertLess(outcomes[1][1], 10)
        finally:
            shutil.rmtree(out, ignore_errors=True)


def _exchange_with_narrowed_object_group(rank, port, narrow, result):
    """Child process: two gloo ranks; with ``narrow`` the platform narrows object collectives to a per-rank group
    (as NPU's Megatron DP Gloo group does under TP/PP). Rank 1's write fails; rank 0 must still hear of it."""
    import torch.distributed as dist
    from datetime import timedelta
    from twinkle.utils import framework
    from twinkle.utils.platforms import Platform
    os.environ.update({'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        own = [dist.new_group([r]) for r in range(2)][rank]
        with mock.patch.object(Platform.get_platform(), 'resolve_object_collective_group',
                               staticmethod(lambda mesh: own if narrow else None)):
            if narrow:
                assert len(framework.Framework.all_gather_object(rank)) == 1  # the narrowing is in effect
            error = st.WriteLease.gather_outcome(OSError('shard upload failed') if rank == 1 else None)
            _, parts = st._gather(None, rank)
            group = st._save_group()
            result.put((rank, type(error).__name__ if error else None, parts,
                        None if group is None else dist.get_world_size(group), st._save_group() is group))
    finally:
        dist.destroy_process_group()


class TestSaveExchangesSpanEveryRank(unittest.TestCase):
    """The seal's exchanges cover every rank even where the platform narrows object collectives."""

    def _run(self, narrow):
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        ctx = multiprocessing.get_context('spawn')
        result = ctx.Queue()
        ranks = [ctx.Process(target=_exchange_with_narrowed_object_group, args=(r, port, narrow, result))
                 for r in range(2)]
        for rank in ranks:
            rank.start()
        outcomes = {r: rest for r, *rest in (result.get(timeout=120) for _ in ranks)}
        for rank in ranks:
            rank.join(30)
        return outcomes

    def test_a_failure_on_another_parallel_group_reaches_every_rank(self):
        outcomes = self._run(narrow=True)
        self.assertEqual(outcomes[0][0], 'RuntimeError')  # rank 0 heard of rank 1's failure
        self.assertEqual(outcomes[1][0], 'OSError')
        for rank in (0, 1):
            _, parts, group_size, reused = outcomes[rank]
            self.assertEqual(parts, [0, 1])
            self.assertEqual(group_size, 2)  # a Gloo group over every rank, made once
            self.assertTrue(reused)

    def test_the_default_group_is_kept_where_the_platform_does_not_narrow(self):
        outcomes = self._run(narrow=False)
        self.assertEqual(outcomes[0][0], 'RuntimeError')
        self.assertEqual(outcomes[0][1], [0, 1])
        self.assertIsNone(outcomes[0][2])  # no extra group: GPU / CPU behave as before


if __name__ == '__main__':
    unittest.main()

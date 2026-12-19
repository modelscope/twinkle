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
        path = os.path.join(self.root, f'twinkle-remote-save-{name}')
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

    def test_lease_owns_its_staging_dir_until_discarded(self):
        with mock.patch.dict(os.environ, {'TWINKLE_REMOTE_STAGING_DIR': self.root}):
            lease = st.S3Storage().write_lease('s3://b/out/checkpoint-1')
            self.assertTrue(lease.path.startswith(os.path.join(self.root, 'twinkle-remote-save-')))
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
                mem = st.S3Storage().write_lease('s3://b/out/checkpoint-1')
                st.configure(st.StorageConfig(staging='disk'))
                disk = st.S3Storage().write_lease('s3://b/out/checkpoint-2')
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
        self._pinned = dict(st.RemoteCache._pinned)
        st.RemoteCache._pinned.clear()

    def tearDown(self):
        for fd in st.RemoteCache._pinned.values():
            os.close(fd)
        st.RemoteCache._pinned.clear()
        st.RemoteCache._pinned.update(self._pinned)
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

    def test_failed_range_raises_the_storage_error(self):
        fs = mock.MagicMock()
        fs.cat_ranges.side_effect = lambda *a, **k: (_ for _ in ()).throw(PermissionError('AccessDenied'))
        with self.assertRaisesRegex(PermissionError, 'AccessDenied'):
            st.RemoteCache.get_ranges(fs, 'b/x', 64, os.path.join(self.root, 'x.part'), 32)
        self.assertEqual(fs.cat_ranges.call_args.kwargs.get('on_error'), 'raise')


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


if __name__ == '__main__':
    unittest.main()

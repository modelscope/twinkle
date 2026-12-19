# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint storage media: local disk, OSS and S3, behind local paths.

The medium layer never serializes: it hands out local paths. Remote reads materialize into a
persistent cache (re-downloading when the remote version changed); remote writes stage locally
and upload completion markers LAST so a partial upload never looks complete. ``oss://`` needs
``ossfs``, ``s3://`` needs ``s3fs`` (imported lazily); credentials come from the filesystems'
own environment variables and are never logged.
"""
import dataclasses
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from abc import ABC
from contextlib import contextmanager
from typing import Callable, Iterator, NamedTuple, Optional, Sequence

__all__ = [
    'OSSStorage', 'S3Storage', 'Storage', 'StorageConfig', 'configure', 'get_config', 'to_local', 'write_dir',
    'local_run_dir', 'is_remote_url'
]

_REMOTE_SCHEMES = ('oss://', 's3://')


# -- configuration ---------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class StorageConfig:
    """Process-wide object-storage settings.

    Args:
        region: The S3 bucket region (e.g. ``ap-northeast-1``). It takes precedence over the region in
            ``FSSPEC_S3`` and over the aiobotocore defaults (``AWS_DEFAULT_REGION`` / ``~/.aws/config``).
        options: fsspec filesystem options, e.g. ``{"endpoint_url": ...}``, ``{"client_kwargs": {...}}``,
            ``{"max_concurrency": 16}``. ``client_kwargs`` merges key by key with ``FSSPEC_S3``.
        upload_mode: Remote saves only. ``'sync'`` uploads inside :meth:`WriteLease.commit`; ``'background'``
            returns once the checkpoint is staged, uploads on the storage's :class:`UploadQueue`, and seals it
            at the next commit or :meth:`Storage.seal_uploads`.
        staging: Remote saves only. ``'disk'`` stages under ``TWINKLE_REMOTE_STAGING_DIR``; ``'memory'``
            stages in a RAM tmpfs (``TWINKLE_MEMORY_STAGING_DIR``), so the checkpoint never touches local disk.
    """

    region: Optional[str] = None
    options: dict = dataclasses.field(default_factory=dict)
    upload_mode: str = 'sync'
    staging: str = 'disk'

    def __post_init__(self):
        if not isinstance(self.options, dict):
            raise ValueError(f'storage options must be a dict, got {self.options!r}')
        if self.upload_mode not in ('sync', 'background'):
            raise ValueError(f"upload_mode must be 'sync' or 'background', got {self.upload_mode!r}")
        if self.staging not in ('disk', 'memory'):
            raise ValueError(f"staging must be 'disk' or 'memory', got {self.staging!r}")

    def fs_options(self, scheme: str = 's3://') -> dict:
        """The fsspec options every ``scheme`` filesystem is created with (also usable for HF ``datasets``).

        ``FSSPEC_<PROTOCOL>`` settings still apply; only the keys set here override them. ``client_kwargs`` is
        merged key by key, so an ``endpoint_url`` configured through ``FSSPEC_S3`` survives a region override.
        """
        options = dict(self.options)
        if scheme == 's3://':
            import fsspec.config

            # fsspec replaces FSSPEC_S3's client_kwargs wholesale with explicit ones, so merge them here:
            # FSSPEC_S3 < options < region.
            if self.region or options.get('client_kwargs'):
                client_kwargs = dict((fsspec.config.conf.get('s3') or {}).get('client_kwargs') or {})
                client_kwargs.update(options.get('client_kwargs') or {})
                if self.region:
                    client_kwargs['region_name'] = self.region
                options['client_kwargs'] = client_kwargs
            if os.environ.get('TWINKLE_STORAGE_MAX_CONCURRENCY') and 'max_concurrency' not in options:
                options['max_concurrency'] = _max_concurrency()
        return options


#: The configuration as JSON in the environment, so torchrun / Ray workers spawned afterwards inherit it.
_CONFIG_ENV = 'TWINKLE_STORAGE_CONFIG'


def configure(config: StorageConfig) -> None:
    """Set the process-wide storage configuration (replacing any earlier one); spawned workers inherit it."""
    os.environ[_CONFIG_ENV] = json.dumps(dataclasses.asdict(config))


def get_config() -> StorageConfig:
    """The process-wide storage configuration; defaults when :func:`configure` was never called."""
    raw = os.environ.get(_CONFIG_ENV)
    return StorageConfig(**json.loads(raw)) if raw else StorageConfig()


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError as e:
        raise ValueError(f'{name} must be an integer, got {value!r}') from e


def _max_files() -> int:
    """How many objects one transfer moves concurrently (``TWINKLE_STORAGE_MAX_FILES``, default 16)."""
    return max(1, _env_int('TWINKLE_STORAGE_MAX_FILES', 16))


def _max_concurrency() -> int:
    """Concurrent parts / ranges within one large object (``TWINKLE_STORAGE_MAX_CONCURRENCY``, default 10)."""
    return max(1, _env_int('TWINKLE_STORAGE_MAX_CONCURRENCY', 10))


def _chunksize() -> int:
    """Range size for a parallel download of one large object (``TWINKLE_STORAGE_CHUNKSIZE``, default 32 MiB)."""
    return max(2**20, _env_int('TWINKLE_STORAGE_CHUNKSIZE', 32 * 2**20))


def _try_flock(fd: int, exclusive: bool = True) -> bool:
    import fcntl
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


# -- staging ---------------------------------------------------------------------------------------
_STAGING_PREFIX = 'twinkle-remote-save-'
_staging_cleaned: set = set()


def _staging_root(memory: bool) -> str:
    """Where remote saves are staged before upload.

    Disk: ``TWINKLE_REMOTE_STAGING_DIR``, else ``$TWINKLE_REMOTE_CACHE_DIR/staging``, else the system temp dir;
    it needs room for two checkpoints (one uploading, one being written). Memory: ``TWINKLE_MEMORY_STAGING_DIR``
    (default ``/dev/shm/twinkle-staging``), a tmpfs with the same room; containers need a large ``/dev/shm``.
    """
    if memory:
        root = os.environ.get('TWINKLE_MEMORY_STAGING_DIR') or '/dev/shm/twinkle-staging'
        if not os.path.isdir(os.path.dirname(root.rstrip('/')) or '/'):
            raise FileNotFoundError(f'{root}: no tmpfs to stage checkpoints in memory; '
                                    'set TWINKLE_MEMORY_STAGING_DIR.')
    else:
        root = os.environ.get('TWINKLE_REMOTE_STAGING_DIR')
        if not root and os.environ.get('TWINKLE_REMOTE_CACHE_DIR'):
            root = os.path.join(os.environ['TWINKLE_REMOTE_CACHE_DIR'], 'staging')
        root = root or tempfile.gettempdir()
    os.makedirs(root, exist_ok=True)
    return root


def _cleanup_stale_staging(root: str) -> list:
    """Delete staging dirs no live process owns; returns the removed paths.

    Every staging dir is ``flock``-ed by its owner through an fd on the dir itself for the dir's lifetime, so
    a dir whose lock can be taken has no owner -- on this host or in another container sharing the disk. The
    root must be a local disk or tmpfs: ``flock`` is not reliable on NFS.
    """
    removed = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not name.startswith(_STAGING_PREFIX):
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        except (FileNotFoundError, NotADirectoryError):
            continue  # its owner just discarded it, or not a staging dir
        try:
            # A concurrent cleanup may have removed it while this one waited for the fd: skip it then.
            if _try_flock(fd) and os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path)
        finally:
            os.close(fd)
    return removed


def _new_staging_dir(memory: bool) -> tuple:
    """A fresh staging dir and the fd that holds its owner lock (released when the lease is discarded)."""
    root = _staging_root(memory)
    if root not in _staging_cleaned:
        _staging_cleaned.add(root)
        stale = _cleanup_stale_staging(root)
        if stale:
            from .logger import get_logger
            get_logger().warning(f'Removed {len(stale)} staging dir(s) left by crashed saves under {root}')
    # Created under a name cleanup ignores, locked, then renamed into place: a concurrent cleanup never sees
    # it unowned. The lock follows the inode through the rename.
    pending = tempfile.mkdtemp(prefix=f'.{_STAGING_PREFIX}', dir=root)
    fd = os.open(pending, os.O_RDONLY | os.O_DIRECTORY)
    _try_flock(fd)
    path = os.path.join(root, os.path.basename(pending)[1:])
    os.rename(pending, path)
    return path, fd


def _pattern_allows(rel: str, allow_patterns: Sequence[str] | None, ignore_patterns: Sequence[str] | None) -> bool:
    """``huggingface_hub`` filter semantics: ``fnmatch`` on the relative path."""
    if allow_patterns and not any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
        return False
    if ignore_patterns and any(fnmatch.fnmatch(rel, p) for p in ignore_patterns):
        return False
    return True


def _info_mtime_ns(info: dict) -> int:
    """An fsspec listing entry's modification time in ns (object stores: the server-side LastModified)."""
    stamp = info.get('LastModified') or info.get('mtime') or 0
    if hasattr(stamp, 'timestamp'):
        stamp = stamp.timestamp()
    return int(float(stamp) * 1e9)


def is_remote_url(path) -> bool:
    """Whether ``path`` names an object-storage location rather than a local path."""
    return isinstance(path, str) and path.startswith(_REMOTE_SCHEMES)


class StorageEntry(NamedTuple):
    """One directory listing entry; ``path`` is the full path/URL, ``mtime_ns`` orders rotation."""

    name: str
    path: str
    is_dir: bool
    mtime_ns: int


# -- the write transaction -------------------------------------------------------------------------
class WriteLease:
    """A local directory to serialize into, flushed by ``flush_files`` / ``upload_markers``.

    ``path`` is the real target locally, a private staging copy remotely. ``markers`` are the
    checkpoint's completion markers; they upload LAST, after every rank's ``flush_files`` landed.
    """

    def __init__(self,
                 path: str,
                 target: str,
                 markers: Sequence[str] = (),
                 storage: Optional['Storage'] = None,
                 staging_fd: int | None = None):
        self.path = path
        self.target = target
        self.markers = tuple(markers)
        #: the storage that created the lease; every flush below no-ops on its ``remote`` flag
        self.storage = storage
        #: zero-arg callable the owner may set, run after a multi-rank flush seals
        #: (the training save uses it for save_total_limit rotation); None runs nothing
        self.rotate: Optional[Callable[[], None]] = None
        #: fd holding the staging dir's owner lock (remote leases only), released by ``discard``
        self._staging_fd = staging_fd

    def flush_files(self) -> None:
        """Upload the staged non-marker files (no-op locally)."""
        if self.storage.remote:
            self.storage._upload_lease(self, markers=False)

    def upload_markers(self) -> None:
        """Upload the completion markers last, sealing the checkpoint (no-op locally)."""
        if self.storage.remote:
            self.storage._upload_lease(self, markers=True)

    def seal(self, error: Optional[BaseException] = None) -> None:
        """Seal a save: cross-rank outcome first, then markers, cleanup and rotation.

        Markers go up only once every rank's files landed; a failure on ANY rank raises on all
        of them, before ``rotate``, so a marker-less directory never counts as the current save.
        """
        if self.storage.remote:
            error = self.gather_outcome(error)
            if error is not None:
                self.abort()
                raise error
            try:
                self.upload_markers()
            except BaseException:
                self.abort()
                raise
            self.discard()
        elif error is not None:
            raise error
        self.rotate and self.rotate()

    @staticmethod
    def gather_outcome(error: Optional[BaseException]) -> Optional[BaseException]:
        """Exchange the ranks' write outcomes; the failure to raise on this rank, or None.

        Every rank (including a failing one) arrives, so all raise instead of hanging in a barrier.
        """
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return error
        from twinkle.utils.framework import Framework

        failures = Framework.all_gather_object(error is not None)
        if not any(failures):
            return None
        return error or RuntimeError(
            'Another rank failed to write its checkpoint files; the checkpoint is left without '
            'its completion markers and must not be resumed from.')

    def commit(self) -> None:
        """Every rank calls it once the save is written; the storage decides when it uploads and seals.

        Locally, and for a ``'sync'`` remote storage, that is :meth:`flush_and_seal` right here; under
        ``upload_mode='background'`` the storage's :class:`UploadQueue` takes it over.
        """
        self.storage.commit_lease(self)

    def flush_and_seal(self) -> None:
        """Flush this rank's files, then seal; a flush failure is carried into the seal, which raises it."""
        error = None
        try:
            self.flush_files()
        except BaseException as e:  # noqa: BLE001 -- reported to the seal, which re-raises it
            error = e
        self.seal(error)

    def discard(self) -> None:
        """Delete the staging directory after a successful flush (no-op locally)."""
        if self.storage.remote:
            shutil.rmtree(self.path, ignore_errors=True)
            if self._staging_fd is not None:
                os.close(self._staging_fd)  # releases the owner lock
                self._staging_fd = None

    def abort(self) -> None:
        """Drop this rank's staging copy after a failed write; the shared target is never deleted.

        The missing completion markers mark the directory incomplete; the next rotation sweeps it.
        """
        self.discard()


class UploadQueue:
    """Background uploads of remote leases (``upload_mode='background'``), sealed in save order.

    Uploads run on one uploader thread; seals run on the caller's thread, because a seal holds a cross-rank
    collective and every rank reaches :meth:`seal_all` at the same points: the next commit and
    :meth:`Storage.seal_uploads` (called when a model joins its async saves).
    """

    def __init__(self):
        self._executor = None
        self._pending: list = []

    @property
    def pending(self) -> list:
        """``(lease, future)`` pairs whose upload was submitted but not sealed yet."""
        return list(self._pending)

    def submit(self, lease: WriteLease) -> None:
        from concurrent.futures import ThreadPoolExecutor
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='twinkle-upload')
        self._pending.append((lease, self._executor.submit(lease.flush_files)))

    def seal_all(self) -> None:
        """Wait for every pending upload and seal it; raises the first failure after sealing them all."""
        pending, self._pending = self._pending, []
        first_error = None
        for lease, future in pending:
            error = None
            started = time.monotonic()
            try:
                future.result()
            except BaseException as e:  # noqa: BLE001 -- carried into the seal, which raises it on every rank
                error = e
            waited = time.monotonic() - started
            if waited > 1.0:
                from .logger import get_logger
                get_logger().warning(f'Waited {waited:.1f}s for the upload of {lease.target}; consider a larger '
                                     'save interval or more upload bandwidth (TWINKLE_STORAGE_MAX_FILES / '
                                     'TWINKLE_STORAGE_MAX_CONCURRENCY).')
            # Every lease reaches its seal, even after a failure: a rank that stopped early would leave its
            # peers waiting in the next collective.
            try:
                lease.seal(error)
            except BaseException as e:  # noqa: BLE001
                first_error = first_error or e
        if first_error is not None:
            raise first_error


class Storage(ABC):
    """Medium primitives for checkpoint directories; serialization stays with the model."""

    remote: bool = False

    @staticmethod
    def from_url(path: str) -> 'Storage':
        """Dispatch on the path's scheme: ``oss://`` / ``s3://`` remote, anything else local."""
        if is_remote_url(path):
            return OSSStorage() if path.startswith('oss://') else S3Storage()
        return LocalDiskStorage()

    @staticmethod
    def seal_uploads() -> None:
        """Wait for this process's background uploads and seal them; every rank calls it at the same point."""
        _FsspecStorage.uploads.seal_all()

    # -- write side ----------------------------------------------------------------
    def write_lease(self, path: str, markers: Sequence[str] = ()) -> WriteLease:
        """A local directory to serialize ``path`` into; see :class:`WriteLease`."""
        raise NotImplementedError

    def commit_lease(self, lease: WriteLease) -> None:
        """Upload and seal ``lease`` now (see :meth:`WriteLease.commit`)."""
        lease.flush_and_seal()

    # -- read side -----------------------------------------------------------------
    @contextmanager
    def read_dir(self,
                 path: str,
                 require: Sequence[str] = (),
                 allow_patterns: Sequence[str] | None = None,
                 ignore_patterns: Sequence[str] | None = None) -> Iterator[str]:
        """Yield a local directory holding the path's files.

        ``require`` names lease-relative objects that must exist first: the
        completion markers whose absence means an incomplete checkpoint.
        ``allow_patterns`` / ``ignore_patterns`` (``fnmatch`` on the relative path) limit which remote
        objects are fetched; local paths are returned as they are.
        """
        raise NotImplementedError

    def download_file(self, path: str) -> str:
        """A local path holding the single file's current bytes."""
        raise NotImplementedError

    # -- control-plane primitives (rotation, resume probes) ---------------------------
    def exists(self, path: str) -> bool:
        raise NotImplementedError

    def is_dir(self, path: str) -> bool:
        raise NotImplementedError

    def iterdir(self, path: str) -> list:
        raise NotImplementedError

    def list_files(self, path: str) -> dict:
        """Every file under ``path``: relative path -> modification time in ns (empty when ``path`` is missing).

        On object storage the times are the server's ``LastModified``, one clock for every writer.
        """
        raise NotImplementedError

    def delete_tree(self, path: str) -> None:
        raise NotImplementedError

    def same_dir(self, entry_path: str, other_path: str) -> bool:
        """Whether two directory paths name the same directory (rotation's current-save guard)."""
        raise NotImplementedError

    def copy_into_local(self, source: str, local_target: str) -> None:
        """Copy ``source`` (full path, any medium) into a local target; a missing source is a no-op."""
        raise NotImplementedError


class LocalDiskStorage(Storage):
    """Native pass-through: every primitive is the os/shutil call the code used directly."""

    def write_lease(self, path: str, markers: Sequence[str] = ()) -> WriteLease:
        # The target path IS the lease; the caller's own makedirs calls create it.
        return WriteLease(path, path, storage=self)

    @contextmanager
    def read_dir(self,
                 path: str,
                 require: Sequence[str] = (),
                 allow_patterns: Sequence[str] | None = None,
                 ignore_patterns: Sequence[str] | None = None) -> Iterator[str]:
        for marker in require:
            if not os.path.exists(os.path.join(path, marker)):
                raise FileNotFoundError(f'{os.path.join(path, marker)} is missing: the checkpoint is incomplete '
                                        '(a save still in flight, or a partial write its markers never sealed).')
        yield path

    def download_file(self, path: str) -> str:
        return path

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def is_dir(self, path: str) -> bool:
        return os.path.isdir(path)

    def iterdir(self, path: str) -> list:
        entries = []
        with os.scandir(path) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False) or entry.is_file(follow_symlinks=False):
                    entries.append(
                        StorageEntry(
                            name=entry.name,
                            path=entry.path,
                            is_dir=entry.is_dir(follow_symlinks=False),
                            mtime_ns=entry.stat(follow_symlinks=False).st_mtime_ns,
                        ))
        return entries

    def list_files(self, path: str) -> dict:
        files = {}
        for root, _, names in os.walk(path):
            for name in names:
                full = os.path.join(root, name)
                try:
                    files[os.path.relpath(full, path)] = os.lstat(full).st_mtime_ns
                except FileNotFoundError:
                    pass
        return files

    def delete_tree(self, path: str) -> None:
        shutil.rmtree(path)

    def same_dir(self, entry_path: str, other_path: str) -> bool:
        return os.path.realpath(entry_path) == os.path.realpath(other_path)

    def copy_into_local(self, source: str, local_target: str) -> None:
        if os.path.isfile(source) and os.path.realpath(source) != os.path.realpath(local_target):
            shutil.copy2(source, local_target)


def remote_cache_root() -> str:
    """Root of the persistent object-store cache; a media allowlist needs it to keep ``oss://`` / ``s3://`` media
    readable.
    """
    return os.environ.get('TWINKLE_REMOTE_CACHE_DIR') or os.path.expanduser('~/.cache/twinkle-remote-cache')


def to_local(path: str,
             require: Sequence[str] = (),
             allow_patterns: Sequence[str] | None = None,
             ignore_patterns: Sequence[str] | None = None) -> str:
    """Resolve an ``oss://`` / ``s3://`` path into its persistent local cache directory.

    Local paths pass through unchanged; the cache persists so the returned path stays valid
    (mmap-backed tensors must outlive the read). ``allow_patterns`` / ``ignore_patterns`` limit which remote
    objects are fetched (e.g. skip optimizer states when only the weights are needed).
    """
    storage = Storage.from_url(path)
    with storage.read_dir(
            path, require=require, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns) as local:
        return local


def local_run_dir(path: str) -> str:
    """The local directory for run-level logs under ``path``; local paths pass through unchanged.

    Remote output dirs are checkpoint stores; append-in-place run logs stay on local disk
    under the remote cache home.
    """
    if not is_remote_url(path):
        return path
    return Storage.from_url(path)._cache_dir(path, leaf='runlevel')


@contextmanager
def write_dir(path: str, markers: Sequence[str] = ()) -> Iterator[str]:
    """``with write_dir(target) as local:`` serialize into ``local``; it lands at ``target``.

    Single-writer form for master-only sidecars: the real target locally, a staging copy
    remotely (uploaded on exit, markers last). Multi-rank saves must use ``Storage.write_lease``
    + ``commit`` instead (their marker upload waits on a training-loop barrier).
    """
    storage = Storage.from_url(path)
    lease = storage.write_lease(path, markers=markers)
    os.makedirs(lease.path, exist_ok=True)
    try:
        yield lease.path
        lease.flush_files()
        lease.upload_markers()
    finally:
        # Staging only, never ``abort``: the target is usually shared, so a failed sidecar must
        # not delete what it was added to.
        lease.discard()


def _tree_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                pass
    return total


# -- the read cache ---------------------------------------------------------------------------------
class RemoteCache:
    """The node-local cache of remote objects, shared by every process on the node.

    One entry per URL (``<root>/<scheme>-<sha1>``), holding leaf dirs of files plus a sibling ``.stamps`` tree of
    remote versions, so a re-saved object re-downloads. A process pins (shared ``flock``) every entry it reads
    from, for its lifetime: tensors stay mmap-ed and loaders may open files after the read returned. With
    ``TWINKLE_REMOTE_CACHE_MAX_GB`` set, unpinned entries are evicted least recently used first.

    Locking: eviction holds the root's ``.evict.lock`` exclusively; pinning, size checks and downloads hold it
    shared. A read pins its entry before measuring what it still has to fetch, so no evictor removes the files
    it is checking, and the pin outlives the shared lock that eviction needs released.
    """

    #: a cache entry's name; nothing else under the root is ever evicted
    ENTRY_NAME = re.compile(r'^[a-z0-9]+-[0-9a-f]{40}$')
    #: entries this process pinned -> the fd holding the pin (per process, shared by every instance)
    _pinned: dict = {}

    def __init__(self, root: str | None = None):
        self.root = root or remote_cache_root()

    def entry(self, key: str) -> str:
        return os.path.join(self.root, key)

    def fetch(self, fs, entry: str, leaf: str, items: Sequence[tuple], remote: dict | None = None) -> str:
        """Bring ``items`` (``(obj, info, rel)``) up to date under ``entry/leaf`` and return that dir.

        With ``remote`` (every object under the listed prefix, by relative path), the dir is pruned to match it:
        loaders glob the whole dir, so files the remote no longer holds -- or holds in another version -- go.
        """
        from filelock import FileLock

        cache = os.path.join(entry, leaf)
        self.make_room(entry, self._pin_then_measure(entry, items, cache))
        with self._lock(exclusive=False):
            self.pin(entry)
            os.makedirs(cache, exist_ok=True)
            with FileLock(f'{cache}.lock'):
                self.materialize(fs, items, cache)
                if remote is not None:
                    self.prune(cache, remote)
        return cache

    # -- pinning and eviction ------------------------------------------------------------------
    @contextmanager
    def _lock(self, exclusive: bool) -> Iterator[None]:
        import fcntl
        os.makedirs(self.root, exist_ok=True)
        fd = os.open(os.path.join(self.root, '.evict.lock'), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            os.close(fd)  # releases the flock

    def pin(self, entry: str) -> None:
        """Mark ``entry`` as used now and in use by this process. Call under the shared lock."""
        import fcntl
        os.makedirs(entry, exist_ok=True)
        with open(os.path.join(entry, '.last_used'), 'w') as f:
            f.write(str(time.time()))
        fd = self._pinned.get(entry)
        if fd is not None and os.path.exists(os.path.join(entry, '.inuse')):
            return
        if fd is not None:  # the entry was evicted and recreated since: pin the new one
            os.close(fd)
        fd = os.open(os.path.join(entry, '.inuse'), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_SH)  # cannot block for long: an evictor holds .inuse only under the root lock
        self._pinned[entry] = fd

    def _pin_then_measure(self, entry: str, items: Sequence[tuple], cache: str) -> int:
        with self._lock(exclusive=False):
            self.pin(entry)
            return self.pending_bytes(items, cache)

    @staticmethod
    def _limit() -> int:
        """``TWINKLE_REMOTE_CACHE_MAX_GB`` in bytes; 0 (the default) means no limit."""
        value = os.environ.get('TWINKLE_REMOTE_CACHE_MAX_GB')
        if not value:
            return 0
        try:
            return int(float(value) * 2**30)
        except ValueError as e:
            raise ValueError(f'TWINKLE_REMOTE_CACHE_MAX_GB must be a number, got {value!r}') from e

    def make_room(self, current: str, incoming: int) -> None:
        """Evict least-recently-used entries until ``incoming`` more bytes fit the cap.

        Entries some live process pinned, a remote output dir's run logs (they exist nowhere else) and
        ``current`` are never removed. If what is left is all in use, the download proceeds over the cap with a
        warning rather than failing the run.
        """
        limit = self._limit()
        if not limit or not incoming:
            return
        with self._lock(exclusive=True):
            entries = [
                os.path.join(self.root, name) for name in os.listdir(self.root)
                if self.ENTRY_NAME.match(name) and os.path.isdir(os.path.join(self.root, name))
            ]
            sizes = {path: _tree_size(path) for path in entries}
            total = sum(sizes.values()) + incoming
            if total <= limit:
                return

            def last_used(path):
                stamp = os.path.join(path, '.last_used')
                return os.path.getmtime(stamp) if os.path.exists(stamp) else 0

            candidates = [
                p for p in entries
                if os.path.abspath(p) != os.path.abspath(current) and not os.path.isdir(os.path.join(p, 'runlevel'))
            ]
            freed = 0
            for path in sorted(candidates, key=last_used):
                if total - freed <= limit:
                    break
                fd = os.open(os.path.join(path, '.inuse'), os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    if not _try_flock(fd):
                        continue  # pinned by a live process
                    shutil.rmtree(path, ignore_errors=True)
                    freed += sizes[path]
                finally:
                    os.close(fd)
        if total - freed > limit:
            from .logger import get_logger
            get_logger().warning(f'Remote cache {self.root} holds {(total - freed) / 2**30:.1f} GiB, over '
                                 f'TWINKLE_REMOTE_CACHE_MAX_GB ({limit / 2**30:.1f} GiB): the rest is in use.')

    # -- versions and transfers ------------------------------------------------------------------
    @staticmethod
    def object_stamp(info: dict) -> str:
        """One object's remote version (etag / mtime / size), for cache invalidation."""
        stamp = info.get('ETag') or info.get('etag') or info.get('LastModified') or info.get('mtime') or 0
        if hasattr(stamp, 'timestamp'):
            stamp = stamp.timestamp()
        return f'{stamp}:{info.get("size")}'

    @staticmethod
    def is_current(target: str, stamp_file: str, stamp: str) -> bool:
        if not (os.path.exists(target) and os.path.exists(stamp_file)):
            return False
        with open(stamp_file) as f:
            return f.read() == stamp

    def pending_bytes(self, items: Sequence[tuple], cache: str) -> int:
        """Bytes :meth:`materialize` would download: objects not already current in ``cache``."""
        total = 0
        for _, info, rel in items:
            target = os.path.join(cache, rel)
            if not self.is_current(target, os.path.join(f'{cache}.stamps', rel), self.object_stamp(info)):
                total += int(info.get('size') or 0)
        return total

    def materialize(self, fs, items: Sequence[tuple], cache: str) -> None:
        """Bring every ``(obj, info, rel)`` up to date in ``cache``, transferring concurrently.

        Objects up to two chunks go through one batched ``fs.get`` (``TWINKLE_STORAGE_MAX_FILES`` at a
        time); larger ones are fetched as ``TWINKLE_STORAGE_MAX_CONCURRENCY`` parallel byte ranges, which
        works with every s3fs version (s3fs's own chunked ``get_file`` needs s3fs >= 2026.3, whose fsspec
        pin conflicts with ``datasets <= 4.8``). Each object lands via temp file + ``os.replace`` (mmap readers
        keep their old inode) and only then gets its stamp, so an interrupted transfer never looks cached.
        """
        pending = []
        for obj, info, rel in items:
            target = os.path.join(cache, rel)
            stamp_file = os.path.join(f'{cache}.stamps', rel)
            stamp = self.object_stamp(info)
            if self.is_current(target, stamp_file, stamp):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.makedirs(os.path.dirname(stamp_file), exist_ok=True)
            pending.append((obj, info, target, stamp_file, stamp, f'{stamp_file}.{os.getpid()}.part'))
        if not pending:
            return
        chunksize = _chunksize()
        small = [p for p in pending if (p[1].get('size') or 0) <= 2 * chunksize]
        large = [p for p in pending if (p[1].get('size') or 0) > 2 * chunksize]
        try:
            if small:
                fs.get([p[0] for p in small], [p[5] for p in small], batch_size=_max_files())
            for obj, info, _, _, _, tmp in large:
                self.get_ranges(fs, obj, int(info['size']), tmp, chunksize)
            for _, _, target, stamp_file, stamp, tmp in pending:
                os.replace(tmp, target)
                with open(tmp, 'w') as f:
                    f.write(stamp)
                os.replace(tmp, stamp_file)
        finally:
            for p in pending:
                if os.path.exists(p[5]):
                    os.unlink(p[5])

    @staticmethod
    def get_ranges(fs, obj: str, size: int, tmp: str, chunksize: int) -> None:
        """Download one large object as parallel byte ranges, ``max_concurrency`` ranges per round."""
        group = _max_concurrency()
        starts = list(range(0, size, chunksize))
        with open(tmp, 'wb') as f:
            for i in range(0, len(starts), group):
                batch = starts[i:i + group]
                ends = [min(start + chunksize, size) for start in batch]
                # on_error='raise': a failed range surfaces as its S3 error, not as a TypeError in write()
                for data in fs.cat_ranges([obj] * len(batch), batch, ends, batch_size=len(batch), on_error='raise'):
                    f.write(data)
            if f.tell() != size:
                raise OSError(f'{obj}: downloaded {f.tell()} bytes, expected {size}')

    def prune(self, cache: str, remote: dict) -> None:
        """Drop cached files the remote no longer holds, or holds in another version than the cached one.

        A file the read's patterns filtered out stays only while it still matches the remote object: the dir is
        handed on as the checkpoint, so stale optimizer / shard files must not linger.
        """
        for root, _, files in os.walk(cache):
            for name in files:
                local_file = os.path.join(root, name)
                rel = os.path.relpath(local_file, cache)
                info = remote.get(rel)
                stamp_file = os.path.join(f'{cache}.stamps', rel)
                if info is None or not self.is_current(local_file, stamp_file, self.object_stamp(info)):
                    os.unlink(local_file)
                    if os.path.exists(stamp_file):
                        os.unlink(stamp_file)


# -- object storage -----------------------------------------------------------------------------------
class _FsspecStorage(Storage):
    """The shared fsspec implementation; subclasses only name the protocol."""

    remote = True
    #: scheme prefix, e.g. ``'oss://'``; the fsspec protocol name is the scheme without ``://``
    scheme: str = ''
    #: the distribution providing the filesystem, for the missing-dependency message
    package: str = ''
    #: this process's background uploads, shared by every remote storage so saves seal in order
    uploads = UploadQueue()

    def __init__(self):
        self.cache = RemoteCache()

    @property
    def _fs(self):
        # Lazy: nothing imports ossfs/s3fs until a remote URL is actually used.
        import fsspec

        try:
            return fsspec.filesystem(self.scheme[:-3], **get_config().fs_options(self.scheme))
        except ImportError as e:
            raise ImportError(f'{self.scheme} paths need the {self.package} filesystem; '
                              f'install it (e.g. `pip install {self.package}`) '
                              'and retry.') from e

    def _fs_path(self, path: str) -> str:
        return path[len(self.scheme):]

    def _endpoint(self) -> str:
        """The account/endpoint the filesystem resolves to, for the read-cache key (hashed, never logged)."""
        fs = self._fs
        return str(getattr(fs, 'endpoint_url', None) or getattr(fs, 'endpoint', None) or '')

    def _url(self, fs_path: str) -> str:
        return self.scheme + fs_path

    # -- write side --------------------------------------------------------------
    def write_lease(self, path: str, markers: Sequence[str] = ()) -> WriteLease:
        staging, fd = _new_staging_dir(get_config().staging == 'memory')
        return WriteLease(staging, path, markers=markers, storage=self, staging_fd=fd)

    def commit_lease(self, lease: WriteLease) -> None:
        # Any earlier background upload is sealed first, so saves land (and rotate) in order.
        self.uploads.seal_all()
        if get_config().upload_mode == 'background':
            self.uploads.submit(lease)
        else:
            lease.flush_and_seal()

    def _upload_lease(self, lease: WriteLease, *, markers: bool) -> None:
        # Every rank uploads whatever its own staging holds: the markers live on the
        # rank that writes them (the master), so a rank without them uploads none.
        if not os.path.isdir(lease.path):
            return
        selected = []
        for root, _, files in os.walk(lease.path):
            for name in files:
                local = os.path.join(root, name)
                rel = os.path.relpath(local, lease.path)
                if (rel in lease.markers) != markers:
                    continue
                selected.append((local, rel))
        if not selected:
            return
        fs = self._fs
        remote_root = self._fs_path(lease.target).rstrip('/')
        lpaths = [local for local, _ in selected]
        rpaths = [f'{remote_root}/{rel}' for _, rel in selected]
        # One batched call: async filesystems (s3fs / ossfs) upload up to `batch_size` files at once and
        # split large ones into concurrent multipart parts (`max_concurrency`).
        fs.put(lpaths, rpaths, batch_size=_max_files())

    # -- read side ---------------------------------------------------------------
    def _cache_key(self, path: str) -> str:
        # The endpoint is part of the key: the same bucket path on two endpoints holds different
        # bytes, and version stamps only compare against what this cache last saw.
        endpoint = self._endpoint()
        return f'{self.scheme[:-3]}-{hashlib.sha1(f"{endpoint}/{path}".encode()).hexdigest()}'

    def _cache_dir(self, path: str, *, leaf: str) -> str:
        """``path``'s cache entry's ``leaf`` dir (created)."""
        cache = os.path.join(self.cache.entry(self._cache_key(path)), leaf)
        os.makedirs(cache, exist_ok=True)
        return cache

    @contextmanager
    def read_dir(self,
                 path: str,
                 require: Sequence[str] = (),
                 allow_patterns: Sequence[str] | None = None,
                 ignore_patterns: Sequence[str] | None = None) -> Iterator[str]:
        fs_path = self._fs_path(path).rstrip('/')
        fs = self._fs
        for marker in require:
            if not fs.exists(f'{fs_path}/{marker}'):
                raise FileNotFoundError(f'{os.path.join(path, marker)} is missing: the checkpoint is incomplete '
                                        '(a save still in flight, or a partial upload its markers never sealed).')
        entry = self.cache.entry(self._cache_key(path))
        if not fs.isdir(fs_path):
            # A single object (a media file, one jsonl) materializes as one file, so
            # the yielded local path replaces the URL itself.
            if not fs.exists(fs_path):
                raise FileNotFoundError(f'{path}: no such object.')
            rel = os.path.basename(fs_path)
            cache = self.cache.fetch(fs, entry, 'tree', [(fs_path, fs.info(fs_path), rel)])
            yield os.path.join(cache, rel)
            return
        remote, wanted = {}, []
        for obj, info in (fs.find(fs_path, detail=True) or {}).items():
            rel = obj.rstrip('/')[len(fs_path):].lstrip('/')
            if not rel or info.get('type') == 'directory':
                continue
            remote[rel] = info
            if _pattern_allows(rel, allow_patterns, ignore_patterns):
                wanted.append((obj, info, rel))
        yield self.cache.fetch(fs, entry, 'tree', wanted, remote=remote)

    def download_file(self, path: str) -> str:
        fs = self._fs
        fs_path = self._fs_path(path).rstrip('/')
        rel = os.path.basename(fs_path)
        entry = self.cache.entry(self._cache_key(path))
        return os.path.join(self.cache.fetch(fs, entry, 'files', [(fs_path, fs.info(fs_path), rel)]), rel)

    # -- control-plane primitives ---------------------------------------------------
    def exists(self, path: str) -> bool:
        return self._fs.exists(self._fs_path(path))

    def is_dir(self, path: str) -> bool:
        return self._fs.isdir(self._fs_path(path))

    def iterdir(self, path: str) -> list:
        fs_path = self._fs_path(path)
        entries = []
        # refresh: a listing drives rotation and source expansion, so a stale dircache entry must not hide
        # objects another writer (or another filesystem instance) added since the last listing.
        for info in self._fs.ls(fs_path, detail=True, refresh=True):
            raw = info['name'].rstrip('/')
            name = raw.rsplit('/', 1)[-1]
            # fsspec listing names carry no scheme; re-attach ours so callers can
            # feed entry.path back into this storage's path-taking primitives.
            full = raw if raw.startswith(self.scheme) else self._url(raw)
            is_dir = info.get('type') == 'directory'
            entries.append(StorageEntry(name=name, path=full, is_dir=is_dir, mtime_ns=_info_mtime_ns(info)))
        return entries

    def list_files(self, path: str) -> dict:
        fs_path = self._fs_path(path).rstrip('/')
        files = {}
        # refresh: rotation decides from this listing, so it must see objects other ranks uploaded just now.
        self._fs.invalidate_cache(fs_path)
        for obj, info in (self._fs.find(fs_path, detail=True) or {}).items():
            rel = obj.rstrip('/')[len(fs_path):].lstrip('/')
            if rel and info.get('type') != 'directory':
                files[rel] = _info_mtime_ns(info)
        return files

    def delete_tree(self, path: str) -> None:
        self._fs.rm(self._fs_path(path), recursive=True)

    def same_dir(self, entry_path: str, other_path: str) -> bool:
        return entry_path.rstrip('/') == other_path.rstrip('/')

    def copy_into_local(self, source: str, local_target: str) -> None:
        if self.exists(source):
            os.makedirs(os.path.dirname(local_target), exist_ok=True)
            with open(local_target, 'wb') as f:
                f.write(self._fs.cat_file(self._fs_path(source)))


class OSSStorage(_FsspecStorage):
    scheme = 'oss://'
    package = 'ossfs'


class S3Storage(_FsspecStorage):
    scheme = 's3://'
    package = 's3fs'

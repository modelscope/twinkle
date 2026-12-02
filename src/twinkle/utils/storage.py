# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint storage media: local disk, OSS and S3, behind local paths.

The medium layer never serializes. It hands out LOCAL paths that the
model-side serialization code (safetensors / torch / ``save_pretrained`` /
DeepSpeed / mcore dist_checkpointing, all path APIs) uses unchanged:

- Local paths pass through unchanged; every primitive here is the os/shutil
  call the code used directly.
- ``oss://`` / ``s3://`` reads materialize into a persistent local cache
  (``to_local``; mmap-backed tensors must outlive the read). A cached object
  whose remote version changed re-downloads, so a bucket path overwritten
  after an earlier run never serves the old bytes.
- ``oss://`` / ``s3://`` writes serialize into a private staging directory
  whose flush uploads every staged file, with the checkpoint's completion
  markers LAST, so a partially uploaded directory never looks complete to
  a resume. ``write_dir`` is the single-writer ``with`` form; the multi-rank
  ``save`` path uses ``write_lease`` + ``commit`` (flush, barrier, markers,
  rotation) and defers an async save's seal to a join on the training loop.

Remote filesystems go through fsspec: ``ossfs`` for ``oss://`` (install
``ossfs``), ``s3fs`` for ``s3://`` (install ``s3fs``). Both
are imported lazily on first use, so this module never disturbs the base
import chain. Credentials come from the environment variables the
filesystems themselves read; they are never logged.
"""
import fnmatch
import hashlib
import os
import re
import shutil
import tempfile
import time
from abc import ABC
from contextlib import contextmanager
from typing import Callable, Iterator, NamedTuple, Optional, Sequence

import json

__all__ = [
    'OSSStorage', 'S3Storage', 'Storage', 'to_local', 'write_dir', 'local_run_dir', 'is_remote_url', 'configure',
    'storage_options', 'staging_root', 'memory_staging_root', 'cleanup_stale_staging', 'policy',
    'seal_pending_uploads'
]

_REMOTE_SCHEMES = ('oss://', 's3://')

#: The S3 region set by :func:`configure`, kept in the environment so torchrun / Ray workers spawned
#: afterwards inherit it.
_REGION_ENV = 'TWINKLE_STORAGE_REGION'
#: Extra fsspec filesystem options set by :func:`configure` (JSON), inherited the same way.
_OPTIONS_ENV = 'TWINKLE_STORAGE_OPTIONS'
#: How remote saves are staged, uploaded and retained (JSON, see :func:`policy`), inherited the same way.
_POLICY_ENV = 'TWINKLE_STORAGE_POLICY'
_POLICY_DEFAULTS = {'upload_mode': 'sync', 'staging': 'disk', 'remote_save_total_limit': None}


def configure(*,
              region: str | None = None,
              options: dict | str | None = None,
              upload_mode: str | None = None,
              staging: str | None = None,
              remote_save_total_limit: int | None = None) -> None:
    """Set process-wide object-storage options. Unset arguments keep their current value.

    Args:
        region: The S3 bucket region (e.g. ``ap-northeast-1``). It takes precedence over the region in
            ``FSSPEC_S3`` and over the aiobotocore defaults (``AWS_DEFAULT_REGION`` / ``~/.aws/config``).
        options: fsspec filesystem options (a dict or its JSON), e.g. ``{"endpoint_url": ...}``,
            ``{"client_kwargs": {...}}``, ``{"max_concurrency": 16}``. They reach every filesystem twinkle
            creates and the HF ``datasets`` streams; ``client_kwargs`` merges key by key with ``FSSPEC_S3``.
        upload_mode: Remote saves only. ``'sync'`` uploads inside :meth:`WriteLease.commit`;
            ``'background'`` returns once the checkpoint is staged and uploads on a background thread,
            sealing it at the next commit or :func:`seal_pending_uploads`.
        staging: Remote saves only. ``'disk'`` stages under :func:`staging_root`; ``'memory'`` stages in a
            RAM tmpfs (:func:`memory_staging_root`), so the checkpoint never touches local disk.
        remote_save_total_limit: Remote saves only: completed checkpoints the rotation keeps in the bucket,
            -1 for all. ``None`` follows the ``save_total_limit`` the save passes.
    """
    if region:
        os.environ[_REGION_ENV] = region
    if options:
        if isinstance(options, str):
            options = json.loads(options)
        if not isinstance(options, dict):
            raise ValueError(f'storage options must be a JSON object, got {options!r}')
        os.environ[_OPTIONS_ENV] = json.dumps(options)
    current = policy()
    for key, value, allowed in (('upload_mode', upload_mode, ('sync', 'background')),
                                ('staging', staging, ('disk', 'memory'))):
        if value is not None:
            if value not in allowed:
                raise ValueError(f'{key} must be one of {allowed}, got {value!r}')
            current[key] = value
    if remote_save_total_limit is not None:
        if remote_save_total_limit != -1 and remote_save_total_limit < 1:
            raise ValueError(f'remote_save_total_limit must be >= 1, or -1 to keep every checkpoint, '
                             f'got {remote_save_total_limit}')
        current['remote_save_total_limit'] = remote_save_total_limit
    os.environ[_POLICY_ENV] = json.dumps(current)


def policy() -> dict:
    """The process-wide remote-save policy: ``upload_mode``, ``staging``, ``remote_save_total_limit``."""
    raw = os.environ.get(_POLICY_ENV)
    return {**_POLICY_DEFAULTS, **(json.loads(raw) if raw else {})}


def _configured_options() -> dict:
    raw = os.environ.get(_OPTIONS_ENV)
    return json.loads(raw) if raw else {}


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


def storage_options(scheme: str = 's3://') -> dict:
    """The fsspec options every ``scheme`` filesystem is created with (also handed to HF ``datasets``).

    ``FSSPEC_<PROTOCOL>`` settings still apply; only the keys set here override them. ``client_kwargs`` is
    merged key by key, so an ``endpoint_url`` configured through ``FSSPEC_S3`` survives a region override.
    """
    options: dict = dict(_configured_options())
    if scheme == 's3://':
        import fsspec.config

        # fsspec replaces FSSPEC_S3's client_kwargs wholesale with explicit ones, so merge them here:
        # FSSPEC_S3 < configured options < storage_region.
        region = os.environ.get(_REGION_ENV)
        if region or options.get('client_kwargs'):
            client_kwargs = dict((fsspec.config.conf.get('s3') or {}).get('client_kwargs') or {})
            client_kwargs.update(options.get('client_kwargs') or {})
            if region:
                client_kwargs['region_name'] = region
            options['client_kwargs'] = client_kwargs
        if os.environ.get('TWINKLE_STORAGE_MAX_CONCURRENCY') and 'max_concurrency' not in options:
            options['max_concurrency'] = _max_concurrency()
    return options


def staging_root() -> str | None:
    """Where remote saves are staged before upload; ``None`` means the system temp dir.

    ``TWINKLE_REMOTE_STAGING_DIR`` wins, then ``$TWINKLE_REMOTE_CACHE_DIR/staging``. Point it at a disk with
    room for two checkpoints (one being uploaded, one being written): ``/tmp`` is often small on cloud hosts.
    """
    root = os.environ.get('TWINKLE_REMOTE_STAGING_DIR')
    if not root and os.environ.get('TWINKLE_REMOTE_CACHE_DIR'):
        root = os.path.join(os.environ['TWINKLE_REMOTE_CACHE_DIR'], 'staging')
    if root:
        os.makedirs(root, exist_ok=True)
    return root or None


def memory_staging_root() -> str:
    """Where ``staging='memory'`` saves are staged: a RAM-backed tmpfs, so a checkpoint never touches disk.

    ``TWINKLE_MEMORY_STAGING_DIR`` (default ``/dev/shm/twinkle-staging``). It must be a tmpfs with room for two
    checkpoints of this node (one uploading, one being written); containers need a large ``/dev/shm``
    (``--ipc=host`` or ``--shm-size``).
    """
    root = os.environ.get('TWINKLE_MEMORY_STAGING_DIR') or '/dev/shm/twinkle-staging'
    if not os.path.isdir(os.path.dirname(root.rstrip('/')) or '/'):
        raise FileNotFoundError(f'{root}: no tmpfs to stage checkpoints in memory; set TWINKLE_MEMORY_STAGING_DIR.')
    os.makedirs(root, exist_ok=True)
    return root


_STAGING_PREFIX = 'twinkle-remote-save-'
#: Staging dirs without an owner lock (written before locks existed) count as stale after this long.
_UNLOCKED_STAGING_TTL = 24 * 3600
_staging_cleaned: set = set()


def _try_flock(fd: int, exclusive: bool = True) -> bool:
    import fcntl
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def cleanup_stale_staging(root: str | None = None) -> list:
    """Delete staging directories left behind by crashed saves; returns the removed paths.

    Every staging dir has a sibling ``<dir>.lock`` its writer holds ``flock``-ed for the dir's lifetime,
    so a dir whose lock can be taken has no live owner -- on this host or in another container sharing
    the disk -- and is safe to delete. Runs once per process and staging root, before the first remote
    save stages anything. The root must be a local disk: ``flock`` is not reliable on NFS.
    """
    root = root or staging_root() or tempfile.gettempdir()
    removed = []
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return removed
    now = time.time()
    for name in names:
        path = os.path.join(root, name)
        if not name.startswith(_STAGING_PREFIX) or name.endswith('.lock') or not os.path.isdir(path):
            continue
        lock = f'{path}.lock'
        if os.path.exists(lock):
            try:
                fd = os.open(lock, os.O_RDWR)
            except FileNotFoundError:
                continue  # its owner just finished and removed it
            try:
                if not _try_flock(fd):
                    continue  # a live save owns it
                shutil.rmtree(path, ignore_errors=True)
                os.unlink(lock)
            finally:
                os.close(fd)
        elif now - os.path.getmtime(path) > _UNLOCKED_STAGING_TTL:
            shutil.rmtree(path, ignore_errors=True)
        else:
            continue
        removed.append(path)
    return removed


def _new_staging_dir(memory: bool = False) -> tuple:
    """A fresh staging dir plus the open fd of its owner lock (held until the lease is discarded)."""
    root = memory_staging_root() if memory else (staging_root() or tempfile.gettempdir())
    if root not in _staging_cleaned:
        _staging_cleaned.add(root)
        stale = cleanup_stale_staging(root)
        if stale:
            from .logger import get_logger
            get_logger().warning(f'Removed {len(stale)} staging dir(s) left by crashed saves under {root}')
    # The lock exists (and is held) before the dir: a concurrent cleanup never sees an unowned dir.
    fd, lock = tempfile.mkstemp(prefix=_STAGING_PREFIX, suffix='.lock', dir=root)
    _try_flock(fd)
    path = lock[:-len('.lock')]
    os.mkdir(path)
    return path, fd


def _pattern_allows(rel: str, allow_patterns: Sequence[str] | None,
                    ignore_patterns: Sequence[str] | None) -> bool:
    """``huggingface_hub`` filter semantics: ``fnmatch`` on the relative path."""
    if allow_patterns and not any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
        return False
    if ignore_patterns and any(fnmatch.fnmatch(rel, p) for p in ignore_patterns):
        return False
    return True


def is_remote_url(path) -> bool:
    """Whether ``path`` names an object-storage location rather than a local path."""
    return isinstance(path, str) and path.startswith(_REMOTE_SCHEMES)


class StorageEntry(NamedTuple):
    """One directory listing entry; ``path`` is the full path/URL, ``mtime_ns`` orders rotation."""

    name: str
    path: str
    is_dir: bool
    mtime_ns: int


class WriteLease:
    """A local directory to serialize into, flushed by ``flush_files`` / ``upload_markers``.

    ``path`` is what the serialization code writes to: the real target for a
    local destination, a private staging copy for a remote one. ``markers``
    are lease-relative files a resume treats as the checkpoint's completion
    markers; they upload LAST (``upload_markers``), after every rank's
    ``flush_files`` landed, so a partially uploaded directory never looks
    complete.
    """

    def __init__(self, path: str, target: str, markers: Sequence[str] = (),
                 storage: Optional['Storage'] = None):
        self.path = path
        self.target = target
        self.markers = tuple(markers)
        #: the storage that created the lease; every flush below no-ops on its ``remote`` flag
        self.storage = storage
        #: zero-arg callable the owner may set, run after a multi-rank flush seals
        #: (the training save uses it for save_total_limit rotation); None runs nothing
        self.rotate: Optional[Callable[[], None]] = None
        #: fd of the staging dir's owner lock (remote leases only), released by ``discard``
        self._lock_fd: int | None = None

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

        ``error`` is this rank's own write failure, if any; :meth:`gather_outcome` brings
        every rank's outcome to every rank, so the seal is the one synchronization point
        of a save: the markers go up only once every rank's files landed, and a failure on
        ANY rank surfaces on all of them. The remote machinery is shared by the synchronous
        ``commit`` and the deferred async seal -- the background tail cannot touch the
        training collectives, so both callers hold the collective here, on a thread that
        may. A failed save raises before ``rotate``: a marker-less directory must never
        count as the current save and push an older complete one out of the retention window.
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

        This replaces the plain barrier a seal used to hold: a rank whose write failed never
        reached that barrier, so its peers sat in it until the process group timed out with
        nothing on the console. Here the failing rank arrives too and reports, every rank
        learns the save is broken, and all of them raise instead of sealing it.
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
        """Flush this rank's files, then seal: cross-rank outcome, markers, cleanup, rotation.

        The synchronous multi-rank save's single verb (every rank calls it; the seal's
        collective orders all files before the markers, and raises on every rank when any
        write failed). Local leases skip the remote machinery; rotation still runs through
        ``seal``.

        Under ``policy()['upload_mode'] == 'background'`` a remote lease returns once its files are
        staged: the upload runs on the storage's uploader thread and the seal waits for the next commit
        (or :func:`seal_pending_uploads`) -- points every rank reaches, so the seal's collective stays on
        the main thread. Any earlier background upload is sealed first, so saves land in order.
        """
        seal_pending_uploads()
        if self.storage.remote and policy()['upload_mode'] == 'background':
            _uploads.submit(self)
            return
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
            if self._lock_fd is not None:
                try:
                    os.unlink(f'{self.path}.lock')
                except FileNotFoundError:
                    pass
                os.close(self._lock_fd)
                self._lock_fd = None

    def abort(self) -> None:
        """Drop this rank's staging copy after a failed write; what landed stays as it is.

        The target is shared by every rank of the save, so nothing here deletes it: the
        completion markers never went up, which is what marks the directory incomplete to a
        resume, and the next rotation sweeps a marker-less directory away.
        """
        self.discard()


class _BackgroundUploads:
    """The uploader thread of ``upload_mode='background'`` and the leases waiting to be sealed."""

    def __init__(self):
        self._executor = None
        self._pending: list = []

    def submit(self, lease: WriteLease) -> None:
        from concurrent.futures import ThreadPoolExecutor
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='twinkle-upload')
        self._pending.append((lease, self._executor.submit(lease.flush_files)))

    def seal_all(self) -> None:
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


_uploads = _BackgroundUploads()


def seal_pending_uploads() -> None:
    """Wait for background uploads and seal them (markers, cleanup, rotation); raises the first failure.

    Every rank must call it at the same point (the seal holds a collective). :meth:`WriteLease.commit` calls
    it before each save; training code calls it once more at the end, so the last checkpoint is sealed.
    """
    _uploads.seal_all()


class Storage(ABC):
    """Medium primitives for checkpoint directories; serialization stays with the model."""

    remote: bool = False

    @staticmethod
    def from_url(path: str) -> 'Storage':
        """Dispatch on the path's scheme: ``oss://`` / ``s3://`` remote, anything else local."""
        if is_remote_url(path):
            return OSSStorage() if path.startswith('oss://') else S3Storage()
        return LocalDiskStorage()

    # -- write side ----------------------------------------------------------------
    def write_lease(self, path: str, markers: Sequence[str] = ()) -> WriteLease:
        """A local directory to serialize ``path`` into; see :class:`WriteLease`.

        A remote save is staged on disk or in RAM according to ``policy()['staging']``.
        """
        raise NotImplementedError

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
        # The target path IS the lease; the caller's own makedirs calls create it,
        # exactly as before this abstraction existed.
        return WriteLease(path, path, storage=self)

    @contextmanager
    def read_dir(self,
                 path: str,
                 require: Sequence[str] = (),
                 allow_patterns: Sequence[str] | None = None,
                 ignore_patterns: Sequence[str] | None = None) -> Iterator[str]:
        for marker in require:
            if not os.path.exists(os.path.join(path, marker)):
                raise FileNotFoundError(
                    f'{os.path.join(path, marker)} is missing: the checkpoint is incomplete '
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
                    entries.append(StorageEntry(
                        name=entry.name,
                        path=entry.path,
                        is_dir=entry.is_dir(follow_symlinks=False),
                        mtime_ns=entry.stat(follow_symlinks=False).st_mtime_ns,
                    ))
        return entries

    def delete_tree(self, path: str) -> None:
        shutil.rmtree(path)

    def same_dir(self, entry_path: str, other_path: str) -> bool:
        return os.path.realpath(entry_path) == os.path.realpath(other_path)

    def copy_into_local(self, source: str, local_target: str) -> None:
        if os.path.isfile(source) and os.path.realpath(source) != os.path.realpath(local_target):
            shutil.copy2(source, local_target)


def to_local(path: str,
             require: Sequence[str] = (),
             allow_patterns: Sequence[str] | None = None,
             ignore_patterns: Sequence[str] | None = None) -> str:
    """Resolve an ``oss://`` / ``s3://`` path into its persistent local cache directory.

    Local paths pass through unchanged. The cache persists (mmap-backed tensors must
    outlive the read; re-reads skip the download), so the returned path stays valid
    after this call returns. ``allow_patterns`` / ``ignore_patterns`` limit which remote objects are
    fetched (e.g. skip optimizer states when only the weights are needed).
    """
    storage = Storage.from_url(path)
    with storage.read_dir(path, require=require, allow_patterns=allow_patterns,
                          ignore_patterns=ignore_patterns) as local:
        return local


def local_run_dir(path: str) -> str:
    """The local directory for run-level logs (metrics, summaries, eval/rollout dumps) under ``path``.

    Local paths pass through unchanged. An ``oss://`` / ``s3://`` output dir is a
    checkpoint store; its run logs, which are appended in place, stay on local disk
    under the remote cache home instead of a bogus ``./oss:`` tree.
    """
    if not is_remote_url(path):
        return path
    return Storage.from_url(path)._cache_dir(path, leaf='runlevel')


@contextmanager
def write_dir(path: str, markers: Sequence[str] = ()) -> Iterator[str]:
    """``with write_dir(target) as local:`` serialize into ``local``; it lands at ``target``.

    The single-writer form: ``local`` is the real target locally (zero change;
    the directory is created here, like the ``makedirs`` the local callers used
    to run themselves), a staging copy remotely (uploaded on exit, markers last,
    staging deleted). For master-only sidecars. The multi-rank training ``save``
    cannot use this: its marker upload must wait on a barrier only the training
    loop can hold, so it uses ``Storage.write_lease`` + ``commit`` instead.
    """
    storage = Storage.from_url(path)
    lease = storage.write_lease(path, markers=markers)
    os.makedirs(lease.path, exist_ok=True)
    try:
        yield lease.path
        lease.flush_files()
        lease.upload_markers()
    finally:
        # Staging only, never ``abort``: the target is usually shared (a sidecar into a
        # checkpoint other writers sealed, args.json into the whole output dir), so a
        # failed sidecar must not delete what it was added to.
        lease.discard()


def _cache_root() -> str:
    return os.environ.get('TWINKLE_REMOTE_CACHE_DIR') or os.path.expanduser('~/.cache/twinkle-remote-cache')


def _cache_limit() -> int:
    """``TWINKLE_REMOTE_CACHE_MAX_GB`` in bytes; 0 (the default) means no limit."""
    value = os.environ.get('TWINKLE_REMOTE_CACHE_MAX_GB')
    if not value:
        return 0
    try:
        return int(float(value) * 2**30)
    except ValueError as e:
        raise ValueError(f'TWINKLE_REMOTE_CACHE_MAX_GB must be a number, got {value!r}') from e


#: cache entries this process uses, pinned (shared flock) for its lifetime: their files may be mmap-ed
_pinned_entries: dict = {}
#: a cache entry is one URL's directory, ``<scheme>-<sha1 of the URL>``; nothing else under the root is evicted
_ENTRY_NAME = re.compile(r'^[a-z0-9]+-[0-9a-f]{40}$')


@contextmanager
def _cache_root_lock(exclusive: bool) -> Iterator[None]:
    """The cache root's eviction lock: eviction holds it exclusively, pin + download hold it shared.

    So no reader is ever between pinning an entry and finishing its download while an evictor decides what
    to delete, and the evictor never deletes an entry a live process pinned.
    """
    import fcntl
    root = _cache_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(os.path.join(root, '.evict.lock'), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)  # releases the flock


def _pin_cache_entry(entry: str) -> None:
    """Mark ``entry`` (one URL's cache, ``<root>/<scheme>-<sha1>``) as used now and in use by this process.

    Call under ``_cache_root_lock(exclusive=False)``. The ``.inuse`` shared lock keeps the evictor off
    entries any live process loaded from (tensors stay mmap-ed, and a loader may still be opening the
    files after ``to_local`` returned); ``.last_used`` orders the LRU eviction.
    """
    import fcntl
    os.makedirs(entry, exist_ok=True)
    with open(os.path.join(entry, '.last_used'), 'w') as f:
        f.write(str(time.time()))
    fd = _pinned_entries.get(entry)
    if fd is not None and os.path.exists(os.path.join(entry, '.inuse')):
        return
    if fd is not None:  # the entry was evicted and recreated since: pin the new one
        os.close(fd)
    fd = os.open(os.path.join(entry, '.inuse'), os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_SH)  # cannot block for long: an evictor holds .inuse only under the root lock
    _pinned_entries[entry] = fd


def _tree_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                pass
    return total


def _make_room(current: str, incoming: int) -> None:
    """Evict least-recently-used cache entries until ``incoming`` more bytes fit ``TWINKLE_REMOTE_CACHE_MAX_GB``.

    ``incoming`` counts only what is about to be downloaded. Runs under the exclusive root lock, so no
    reader is pinning or downloading meanwhile; entries some live process pinned, a remote output dir's
    run logs (they exist nowhere else) and ``current`` are never removed. If what is left is all in use,
    the download proceeds over the limit with a warning rather than failing the run. Call it before
    taking the shared root lock.
    """
    limit = _cache_limit()
    if not limit or not incoming:
        return
    root = _cache_root()
    with _cache_root_lock(exclusive=True):
        entries = [os.path.join(root, name) for name in os.listdir(root)
                   if _ENTRY_NAME.match(name) and os.path.isdir(os.path.join(root, name))]
        sizes = {path: _tree_size(path) for path in entries}
        total = sum(sizes.values()) + incoming
        if total <= limit:
            return

        def last_used(path):
            stamp = os.path.join(path, '.last_used')
            return os.path.getmtime(stamp) if os.path.exists(stamp) else 0

        candidates = [p for p in entries if os.path.abspath(p) != os.path.abspath(current)
                      and not os.path.isdir(os.path.join(p, 'runlevel'))]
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
        get_logger().warning(f'Remote cache {root} holds {(total - freed) / 2**30:.1f} GiB, over '
                             f'TWINKLE_REMOTE_CACHE_MAX_GB ({limit / 2**30:.1f} GiB): the rest is in use.')


class _FsspecStorage(Storage):
    """The shared fsspec implementation; subclasses only name the protocol."""

    remote = True
    #: scheme prefix, e.g. ``'oss://'``; the fsspec protocol name is the scheme without ``://``
    scheme: str = ''
    #: the distribution providing the filesystem, for the missing-dependency message
    package: str = ''

    @property
    def _fs(self):
        # Lazy: nothing imports ossfs/s3fs until a remote URL is actually used.
        import fsspec

        try:
            return fsspec.filesystem(self.scheme[:-3], **storage_options(self.scheme))
        except ImportError as e:
            raise ImportError(
                f'{self.scheme} paths need the {self.package} filesystem; '
                f'install it (e.g. `pip install {self.package}`) '
                'and retry.'
            ) from e

    def _fs_path(self, path: str) -> str:
        return path[len(self.scheme):]

    def _endpoint(self) -> str:
        """The account/endpoint the filesystem resolves to, for the read-cache key.

        fsspec filesystems carry the resolved endpoint and credentials as attributes
        (``endpoint_url`` on s3fs, ``endpoint`` on ossfs); none of it is logged, only hashed.
        """
        fs = self._fs
        return str(getattr(fs, 'endpoint_url', None) or getattr(fs, 'endpoint', None) or '')

    def _url(self, fs_path: str) -> str:
        return self.scheme + fs_path

    # -- write side --------------------------------------------------------------
    def write_lease(self, path: str, markers: Sequence[str] = ()) -> WriteLease:
        staging, lock_fd = _new_staging_dir(policy()['staging'] == 'memory')
        lease = WriteLease(staging, path, markers=markers, storage=self)
        lease._lock_fd = lock_fd
        return lease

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
    def _cache_dir(self, path: str, *, leaf: str) -> str:
        # One cache per URL, shared by every process on the node: downloads land through
        # temp file + os.replace under a per-URL file lock, so ranks never see torn files
        # and the first one downloads while the rest reuse it.
        # The endpoint is part of the key: the same bucket path on two endpoints (a staging and
        # a production account) holds different bytes, and the version stamps below only compare
        # against what this cache last saw.
        endpoint = self._endpoint()
        key = f'{self.scheme[:-3]}-{hashlib.sha1(f"{endpoint}/{path}".encode()).hexdigest()}'
        cache = os.path.join(_cache_root(), key, leaf)
        os.makedirs(cache, exist_ok=True)
        return cache

    @contextmanager
    def read_dir(self,
                 path: str,
                 require: Sequence[str] = (),
                 allow_patterns: Sequence[str] | None = None,
                 ignore_patterns: Sequence[str] | None = None) -> Iterator[str]:
        from filelock import FileLock

        fs_path = self._fs_path(path).rstrip('/')
        fs = self._fs
        for marker in require:
            if not fs.exists(f'{fs_path}/{marker}'):
                raise FileNotFoundError(
                    f'{os.path.join(path, marker)} is missing: the checkpoint is incomplete '
                    '(a save still in flight, or a partial upload its markers never sealed).')
        cache = self._cache_dir(path, leaf='tree')
        entry = os.path.dirname(cache)
        single = not fs.isdir(fs_path)
        if single:
            # A single object (a media file, one jsonl) materializes as one file, so
            # the yielded local path replaces the URL itself.
            if not fs.exists(fs_path):
                raise FileNotFoundError(f'{path}: no such object.')
            wanted = [(fs_path, fs.info(fs_path), os.path.basename(fs_path))]
            remote = {}
        else:
            remote = {}
            wanted = []
            for obj, info in (fs.find(fs_path, detail=True) or {}).items():
                rel = obj.rstrip('/')[len(fs_path):].lstrip('/')
                if not rel or info.get('type') == 'directory':
                    continue
                remote[rel] = info
                if _pattern_allows(rel, allow_patterns, ignore_patterns):
                    wanted.append((obj, info, rel))
        _make_room(entry, self._pending_bytes(wanted, cache))
        with _cache_root_lock(exclusive=False):
            _pin_cache_entry(entry)
            os.makedirs(cache, exist_ok=True)
            with FileLock(f'{cache}.lock'):
                self._materialize_many(fs, wanted, cache)
                if single:
                    local = os.path.join(cache, wanted[0][2])
                else:
                    # Drop what the remote no longer holds (a re-saved checkpoint with fewer shards, a
                    # dataset dir that lost a file): loaders glob the whole dir. A file the patterns
                    # filtered out stays only while it still matches the remote object -- the dir is
                    # handed on as the checkpoint, so stale optimizer / shard files must not linger.
                    for root, _, files in os.walk(cache):
                        for name in files:
                            local_file = os.path.join(root, name)
                            rel = os.path.relpath(local_file, cache)
                            info = remote.get(rel)
                            stamp_file = os.path.join(f'{cache}.stamps', rel)
                            if info is None or not self._is_current(local_file, stamp_file,
                                                                    self._object_stamp(info)):
                                os.unlink(local_file)
                                if os.path.exists(stamp_file):
                                    os.unlink(stamp_file)
                    local = cache
        yield local

    def _pending_bytes(self, items: Sequence[tuple], cache: str) -> int:
        """Bytes ``_materialize_many(items)`` would download: objects not already current in ``cache``."""
        total = 0
        for _, info, rel in items:
            target = os.path.join(cache, rel)
            if not self._is_current(target, os.path.join(f'{cache}.stamps', rel), self._object_stamp(info)):
                total += int(info.get('size') or 0)
        return total

    @staticmethod
    def _object_stamp(info: dict) -> str:
        """One object's remote version (etag / mtime / size), for cache invalidation."""
        stamp = info.get('ETag') or info.get('etag') or info.get('LastModified') or info.get('mtime') or 0
        if hasattr(stamp, 'timestamp'):
            stamp = stamp.timestamp()
        return f'{stamp}:{info.get("size")}'

    @staticmethod
    def _is_current(target: str, stamp_file: str, stamp: str) -> bool:
        if not (os.path.exists(target) and os.path.exists(stamp_file)):
            return False
        with open(stamp_file) as f:
            return f.read() == stamp

    def _materialize(self, fs, obj: str, info: dict, cache: str, rel: str) -> str:
        """Download ``obj`` to ``cache/rel`` unless the cached copy matches the remote version.

        The version stamp lives in a sibling ``{cache}.stamps`` tree (never beside the
        data: the cache dir is handed to loaders and hub pushes as the checkpoint itself),
        so a bucket path overwritten after an earlier run re-downloads instead of serving
        the old bytes. The temp file sits there too and lands via ``os.replace``: no torn
        file is ever visible, and mmap readers keep their old inode.
        """
        self._materialize_many(fs, [(obj, info, rel)], cache)
        return os.path.join(cache, rel)

    def _materialize_many(self, fs, items: Sequence[tuple], cache: str) -> None:
        """Bring every ``(obj, info, rel)`` up to date in ``cache``, transferring concurrently.

        Objects up to two chunks go through one batched ``fs.get`` (``TWINKLE_STORAGE_MAX_FILES`` at a
        time); larger ones are fetched as ``TWINKLE_STORAGE_MAX_CONCURRENCY`` parallel byte ranges, which
        works with every s3fs version (s3fs's own chunked ``get_file`` needs s3fs >= 2026.3, whose fsspec
        pin conflicts with ``datasets <= 4.8``). Each object lands via temp file + ``os.replace`` and
        only then gets its stamp, so an interrupted transfer is never mistaken for a cached one.
        """
        pending = []
        for obj, info, rel in items:
            target = os.path.join(cache, rel)
            stamp_file = os.path.join(f'{cache}.stamps', rel)
            stamp = self._object_stamp(info)
            if self._is_current(target, stamp_file, stamp):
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
                self._get_ranges(fs, obj, int(info['size']), tmp, chunksize)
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
    def _get_ranges(fs, obj: str, size: int, tmp: str, chunksize: int) -> None:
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

    def download_file(self, path: str) -> str:
        from filelock import FileLock

        fs = self._fs
        fs_path = self._fs_path(path).rstrip('/')
        cache = self._cache_dir(path, leaf='files')
        info = fs.info(fs_path)
        items = [(fs_path, info, os.path.basename(fs_path))]
        _make_room(os.path.dirname(cache), self._pending_bytes(items, cache))
        with _cache_root_lock(exclusive=False):
            _pin_cache_entry(os.path.dirname(cache))
            os.makedirs(cache, exist_ok=True)
            with FileLock(f'{cache}.lock'):
                return self._materialize(fs, fs_path, info, cache, os.path.basename(fs_path))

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
            stamp = info.get('LastModified') or info.get('mtime') or 0
            if hasattr(stamp, 'timestamp'):
                stamp = stamp.timestamp()
            entries.append(StorageEntry(name=name, path=full, is_dir=is_dir, mtime_ns=int(stamp * 1e9)))
        return entries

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

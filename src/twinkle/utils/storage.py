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
import threading
import time
from abc import ABC
from contextlib import contextmanager
from typing import Callable, Iterator, NamedTuple, Optional, Sequence

__all__ = [
    'OSSStorage', 'S3Storage', 'Storage', 'StorageConfig', 'configure', 'get_config', 'to_local', 'release_local',
    'write_dir', 'local_run_dir', 'is_remote_url'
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


#: Uploads: files up to this size are batched; larger ones are uploaded one at a time (multipart).
_UPLOAD_SMALL_BYTES = 64 * 2**20
#: Uploads: total bytes of one batch of small files (s3fs holds each one in memory while sending it).
_UPLOAD_BATCH_BYTES = 256 * 2**20


def _try_flock(fd: int, exclusive: bool = True) -> bool:
    import fcntl
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


# -- staging ---------------------------------------------------------------------------------------
#: The version tag names the ownership protocol (an flock on the dir itself): cleanup only touches dirs of its
#: own protocol, so the live staging dirs of another twinkle version sharing the root are never taken as stale.
_STAGING_PREFIX = 'twinkle-remote-save-v2-'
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
    if not _try_flock(fd):
        os.close(fd)
        os.rmdir(pending)
        raise OSError(f'Cannot flock the staging dir under {root}: without the owner lock, another process could '
                      'delete it mid-save. Stage on a local disk or tmpfs (TWINKLE_REMOTE_STAGING_DIR / '
                      'TWINKLE_MEMORY_STAGING_DIR), not NFS.')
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
#: The completion manifest of a remote save, uploaded LAST -- after every rank's files and the markers landed.
#: Resume and rotation trust only it: ``files`` lists everything the save wrote (all ranks) with sizes; saves are
#: ordered by when it landed, ``seq`` breaking ties within a second.
MANIFEST = '.twinkle_manifest.json'
_MANIFEST_VERSION = 1
#: Uploaded by rank 0 when a remote save starts (after removing any previous manifest of the target) and removed
#: once its manifest landed: a directory holding it but no manifest is this version's save that never finished.
IN_PROGRESS = '.twinkle_save_in_progress'
#: Files a remote checkpoint saved before manifests existed is recognised by (any of them).
_LEGACY_MARKERS = ('trainer_state.json', 'latest_checkpointed_iteration.txt', 'config.json', 'adapter_config.json')


class ManifestError(ValueError):
    """A completion manifest exists but cannot be used (corrupt, or written by an unsupported version)."""


class CheckpointState(NamedTuple):
    """One checkpoint directory as rotation sees it (see :meth:`Storage.checkpoint_states`)."""

    name: str
    path: str
    #: counts toward ``save_total_limit``; ``order`` (a tuple) sorts the complete ones, oldest first
    complete: bool
    order: tuple
    #: an unfinished save that can be removed (older than the current save's first object)
    crashed: bool = False


def _is_internal(rel: str) -> bool:
    return rel in (MANIFEST, IN_PROGRESS)


def _dist_rank() -> int:
    import torch.distributed as dist
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


_SAVE_GROUP = None  # (the default group it was made for, a Gloo group over every rank of it)


def _save_group():
    """The group a save's exchanges run over: every rank of the job (``None``: the default group).

    The platform still decides (``resolve_object_collective_group``), but a save needs all ranks: where it narrows
    object collectives to a subgroup (NPU under Megatron: the DP Gloo group, HCCL cannot carry objects), rank 0
    would seal without the other TP/PP ranks' files and failures. There, a Gloo group over all ranks instead,
    made at the first exchange (every rank reaches each exchange) and reused; like any Gloo group it keeps a
    connection to every other rank, so very large jobs need the fd limit to allow about one per rank.
    """
    global _SAVE_GROUP
    import torch.distributed as dist

    from twinkle.utils.platforms import Platform

    if Platform.get_platform().resolve_object_collective_group(None) is None:
        return None
    world = dist.group.WORLD
    if _SAVE_GROUP is None or _SAVE_GROUP[0] is not world:
        _SAVE_GROUP = (world, dist.new_group(backend='gloo'))
    return _SAVE_GROUP[1]


def _gather(error: Optional[BaseException], payload=None) -> tuple:
    """One collective: every rank's failure flag and ``payload``. Returns (the error to raise here, payloads).

    Every rank (including a failing one) arrives, so all raise instead of hanging in a barrier.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return error, [payload]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (error is not None, payload), group=_save_group())
    if not any(failed for failed, _ in gathered):
        return None, [p for _, p in gathered]
    return error or RuntimeError('Another rank failed while saving this checkpoint; it is left without its '
                                 'completion manifest and must not be resumed from.'), [p for _, p in gathered]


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
        #: rank 0 of a remote save: it marked the target in progress, and the manifest it replaced (bytes or None)
        self._marked = False
        self._previous_manifest = None
        #: this rank started uploading this lease's files
        self._flushed = False
        #: rank 0 of a remote save: the target's objects (relative path -> ETag) before this save started
        self._preexisting: dict = {}
        #: a failure only this rank saw (e.g. rank 0's own file writes), carried into the seal so that every rank
        #: still reaches the seal's exchanges and raises there, instead of the others waiting on this one
        self._error: Optional[BaseException] = None
        #: handed to commit() or to the model's deferred seal; a save that fails before that drops this rank's
        #: staging copy when it leaves the ``with lease:`` block
        self.handed_off = False

    def __enter__(self) -> 'WriteLease':
        """``with lease:`` scopes one save: a failure before the lease is handed off aborts it (see
        :meth:`abort`)."""
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None and not self.handed_off:
            self.abort()
        return False

    def run(self, write: Callable, *args, **kwargs) -> None:
        """Run one of this rank's file writes; its failure is recorded for the seal to raise on every rank.

        The write's own failure must not stop this rank: its peers would wait in the seal's collective until the
        process-group timeout. The seal raises it (:meth:`fail`).
        """
        try:
            write(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 -- carried into the seal
            self.fail(e)

    def fail(self, error: BaseException) -> None:
        """Record a rank-local failure: this rank uploads nothing more, and the seal raises it on every rank.

        Call it, then still :meth:`commit` (or let the deferred seal run): a rank that stopped instead would leave
        its peers waiting in the seal's collective until the process-group timeout.
        """
        self._error = self._error or error

    def flush_files(self) -> None:
        """Upload the staged non-marker files (no-op locally, and after :meth:`fail`)."""
        if self._error is not None:
            return
        if self.storage.remote:
            if any(names for _, _, names in os.walk(self.path)):
                self._flushed = True  # this rank had something to upload
            self.storage._upload_lease(self, markers=False)

    def upload_markers(self) -> None:
        """Upload the completion markers last, sealing the checkpoint (no-op locally)."""
        if self.storage.remote:
            self.storage._upload_lease(self, markers=True)

    def seal(self, error: Optional[BaseException] = None) -> None:
        """Seal a save; every rank calls it, and a failure on ANY rank raises on all of them.

        Remotely, in three collective steps: (1) every rank's files landed -> each uploads its markers; (2) the
        markers landed -> rank 0 uploads the manifest (every rank's files with their sizes), drops the in-progress
        marker and rotates; (3) every rank learns whether that worked, so no rank moves on while another failed. A
        checkpoint without its manifest never counts as complete.
        """
        error = error or self._error
        if not self.storage.remote:
            # Every rank seals: a rank-local failure (``fail``) is exchanged, so all of them raise together.
            error = self.gather_outcome(error)
            if error is not None:
                raise error
            self.rotate and self.rotate()
            return
        error, parts = _gather(error, (self._staged_files(), self._flushed))
        files = [staged for staged, _ in parts]
        uploaded = any(flushed for _, flushed in parts)
        if error is None:
            try:
                self.upload_markers()
            except BaseException as e:  # noqa: BLE001 -- exchanged below
                error = e
            error = self.gather_outcome(error)
        if error is None:
            try:
                if _dist_rank() == 0:
                    self.storage._upload_manifest(self, {rel: size for part in files for rel, size in part})
                    self.rotate and self.rotate()
            except BaseException as e:  # noqa: BLE001 -- exchanged below
                error = e
            error = self.gather_outcome(error)
        if error is not None:
            # When no rank uploaded anything (e.g. rank 0 failed before its own, only files), the target is put back
            # as it was; otherwise files went up and the checkpoint stays marked unfinished.
            self.abort(nothing_uploaded=not uploaded)
            raise error
        self.discard()

    def _staged_files(self) -> list:
        """This rank's staged files as ``(path relative to the lease, size)`` (what it uploads)."""
        files = []
        for root, _, names in os.walk(self.path):
            for name in names:
                local = os.path.join(root, name)
                files.append((os.path.relpath(local, self.path), os.path.getsize(local)))
        return files

    @staticmethod
    def gather_outcome(error: Optional[BaseException]) -> Optional[BaseException]:
        """Exchange the ranks' write outcomes; the failure to raise on this rank, or None.

        Every rank (including a failing one) arrives, so all raise instead of hanging in a barrier.
        """
        return _gather(error)[0]

    def commit(self) -> None:
        """Every rank calls it once the save is written; the storage decides when it uploads and seals.

        Locally, and for a ``'sync'`` remote storage, that is :meth:`flush_and_seal` right here; under
        ``upload_mode='background'`` the storage's :class:`UploadQueue` takes it over.
        """
        self.handed_off = True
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

    def abort(self, nothing_uploaded: Optional[bool] = None) -> None:
        """Drop this rank's staging copy after a failed write; the shared target is never deleted.

        The missing completion manifest marks the directory incomplete; the next rotation sweeps it. When the save
        failed before any rank uploaded anything (``nothing_uploaded``), rank 0 also restores what the target was:
        its previous manifest, and no in-progress marker -- a failed re-save must not ruin the checkpoint it would
        have replaced. Left unset, it is inferred only where it can be known: a single process that never flushed.
        """
        if nothing_uploaded is None:
            import torch.distributed as dist
            alone = not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1
            nothing_uploaded = alone and not self._flushed
        if nothing_uploaded and self._marked:
            self.storage._unmark(self)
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
            import atexit
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='twinkle-upload')
            atexit.register(self._warn_unsealed)
        self._pending.append((lease, self._executor.submit(lease.flush_files)))

    def _warn_unsealed(self) -> None:
        # Sealing needs a collective, which is unsafe at interpreter exit: only say what was left unsealed.
        if self._pending:
            from .logger import get_logger
            get_logger().warning(f'{len(self._pending)} background checkpoint upload(s) were never sealed (no '
                                 'Storage.seal_uploads() / model join before exit); they have no completion '
                                 'manifest and will not be resumed from: ' + ', '.join(lease.target
                                                                                       for lease, _ in self._pending))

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
    def pending_targets() -> set:
        """Targets of this process's background uploads not sealed yet."""
        return {lease.target for lease, _ in _FsspecStorage.uploads.pending}

    @staticmethod
    def seal_uploads() -> None:
        """Wait for this process's background uploads and seal them; every rank calls it at the same point."""
        _FsspecStorage.uploads.seal_all()

    # -- write side ----------------------------------------------------------------
    def write_lease(self, path: str, markers: Sequence[str] = (), *, collective: bool = True) -> WriteLease:
        """A local directory to serialize ``path`` into; see :class:`WriteLease`.

        Remotely every rank of a multi-rank save calls it (``collective=True``): a rank that cannot stage makes all
        of them raise. Single-writer sidecars pass ``collective=False``.
        """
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

    def read_manifest(self, path: str) -> dict | None:
        """The completion manifest at ``path``: None when there is none; raises :class:`ManifestError` if unusable."""
        return None

    def checkpoint_states(self, output_dir: str, names: 're.Pattern', current: str) -> list:
        """The checkpoint directories under ``output_dir`` whose name ``names`` matches, as :class:`CheckpointState`.

        Locally every such directory is complete (it is written in place), ordered by its mtime.
        """
        return [
            CheckpointState(entry.name, entry.path, complete=True, order=(entry.mtime_ns, 0))
            for entry in self.iterdir(output_dir) if entry.is_dir and names.fullmatch(entry.name)
        ]

    def _upload_manifest(self, lease: WriteLease, files: Sequence[str]) -> None:
        """Write ``lease``'s completion manifest (object storage only; a no-op elsewhere)."""

    def _extend_manifest(self, lease: WriteLease) -> None:
        """Add a single writer's files to the sealed checkpoint they landed in (object storage only)."""

    def _unmark(self, lease: WriteLease) -> None:
        """Undo a remote save's start marking (object storage only)."""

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

    def write_lease(self, path: str, markers: Sequence[str] = (), *, collective: bool = True) -> WriteLease:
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
        if storage.remote:
            storage.cache.hold(storage.cache.entry(storage._cache_key(path)))
        return local


def release_local(path: str) -> None:
    """Let the cache evict what :func:`to_local` returned for ``path`` once this process no longer reads it.

    ``to_local`` keeps its entry pinned (the returned files may be opened or mmap-ed after it returns); a
    long-running process that reads many URLs releases what it is done with. Local paths are a no-op.
    """
    if is_remote_url(path):
        storage = Storage.from_url(path)
        storage.cache.drop_hold(storage.cache.entry(storage._cache_key(path)))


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
    lease = storage.write_lease(path, markers=markers, collective=False)
    os.makedirs(lease.path, exist_ok=True)
    try:
        yield lease.path
        lease.flush_files()
        lease.upload_markers()
        # Files added to (or replaced in) a sealed checkpoint -- a sidecar, a converted adapter under it -- join
        # its manifest, which is what a read of the checkpoint trusts.
        storage._extend_manifest(lease)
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
    remote versions, so a re-saved object re-downloads. With ``TWINKLE_REMOTE_CACHE_MAX_GB`` set, unpinned entries
    are evicted least recently used first.

    Pins: a read pins its entry (shared ``flock`` on ``.inuse``) before touching it and releases it when done:
    ``Storage.read_dir`` at the end of its ``with`` block, a failed read at once. :func:`to_local`, whose caller
    uses the path after it returns, converts its read into one *hold* per entry and process (repeated reads do not
    add more), released by :func:`release_local`. Pins and holds are reference counted, under a thread lock.

    Locks, always taken in this order: the entry's ``<root>/<key>.<leaf>.lock`` serializes listing, download and
    pruning of one entry; the root's ``.evict.lock`` is held exclusively by eviction and briefly shared by pinning,
    never across a transfer (a pinned entry is not evicted anyway). The cache's total size is kept in ``.total``,
    so a read under the cap takes no exclusive lock and scans nothing.
    """

    #: a cache entry's name; nothing else under the root is ever evicted
    ENTRY_NAME = re.compile(r'^[a-z0-9]+-[0-9a-f]{40}$')
    #: entries this process pinned -> [fd holding the pin, reference count]; per process, every instance
    _pins: dict = {}
    #: entries :func:`to_local` handed out a path of; each holds one reference in ``_pins``
    _holds: set = set()
    _pins_lock = threading.Lock()

    def __init__(self, root: str | None = None):
        self.root = root or remote_cache_root()

    def entry(self, key: str) -> str:
        return os.path.join(self.root, key)

    def fetch(self, fs, key: str, leaf: str, list_items: Callable[[], tuple]) -> str:
        """Bring an entry's ``leaf`` dir up to date and return it, pinned: the caller :meth:`unpin`-s the entry.

        ``list_items()`` returns ``(items, remote)``: the ``(obj, info, rel)`` to fetch, and -- for a directory --
        every remote object by relative path, so the dir is pruned to match (loaders glob it). It runs under the
        entry lock, so a reader never lists one version and then downloads or prunes over a newer one.
        """
        from filelock import FileLock

        entry = self.entry(key)
        cache = os.path.join(entry, leaf)
        os.makedirs(self.root, exist_ok=True)
        with FileLock(os.path.join(self.root, f'{key}.{leaf}.lock')):
            with self._lock(exclusive=False):
                self.pin(entry)
            try:
                os.makedirs(cache, exist_ok=True)
                self._drop_partials(cache)
                items, remote = list_items()
                # The pin keeps evictors off this entry, so no root lock is held across the transfer: misses on
                # other entries never wait for this download.
                self.make_room(entry, self.pending_bytes(items, cache))
                self.materialize(fs, items, cache)
                if remote is not None:
                    with self._lock(exclusive=False):
                        # Another live process may still open files of the version it read: leave them to it.
                        others = self._pinned_by_others(entry)
                    if not others:
                        self.prune(cache, remote)
                self._record_size(entry)
            except BaseException:
                self.unpin(entry)
                raise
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
        """Take a reference on ``entry`` for this process and mark it used now. Call under the shared lock."""
        import fcntl
        os.makedirs(entry, exist_ok=True)
        with open(os.path.join(entry, '.last_used'), 'w') as f:
            f.write(str(time.time()))
        with self._pins_lock:
            pin = self._pins.get(entry)
            if pin is not None and not os.path.exists(os.path.join(entry, '.inuse')):
                os.close(pin[0])  # the entry was evicted and recreated since: pin the new one
                pin = None
            if pin is None:
                fd = os.open(os.path.join(entry, '.inuse'), os.O_RDWR | os.O_CREAT, 0o644)
                fcntl.flock(fd, fcntl.LOCK_SH)  # an evictor holds .inuse only under the root lock: never long
                pin = self._pins[entry] = [fd, 0]
            pin[1] += 1

    def hold(self, entry: str) -> None:
        """Keep ``entry`` pinned after the read that pinned it ends (at most one hold per entry and process)."""
        with self._pins_lock:
            if entry in self._holds or entry not in self._pins:
                return
            self._holds.add(entry)
            self._pins[entry][1] += 1

    def drop_hold(self, entry: str) -> None:
        with self._pins_lock:
            if entry not in self._holds:
                return
            self._holds.discard(entry)
        self.unpin(entry)

    def unpin(self, entry: str) -> None:
        """Drop one reference; the last one releases the pin, so the entry becomes evictable again."""
        with self._pins_lock:
            pin = self._pins.get(entry)
            if pin is None:
                return
            pin[1] -= 1
            if pin[1] <= 0:
                os.close(pin[0])
                del self._pins[entry]
                self._holds.discard(entry)

    def _pinned_by_others(self, entry: str) -> bool:
        """Whether another live process pins ``entry``. Call under the shared root lock (no evictor meanwhile)."""
        import fcntl
        with self._pins_lock:
            fd = self._pins[entry][0]
            # Convert this process's shared pin to exclusive: that only succeeds if no one else holds it.
            others = not _try_flock(fd, exclusive=True)
            fcntl.flock(fd, fcntl.LOCK_SH)
            return others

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

    #: evict down to this fraction of the cap, so a full cache does not evict (and rescan) on every miss
    LOW_WATERMARK = 0.9

    def _record_size(self, entry: str) -> None:
        """Record the entry's size after a read changed it, and add the change to the cache total.

        Kept whether or not a cap is set: another process on the same cache root may set one.
        """
        old = self._recorded_size(entry)
        new = _tree_size(entry)
        with open(os.path.join(entry, '.size'), 'w') as f:
            f.write(str(new))
        self._add_total(new - old)

    @staticmethod
    def _recorded_size(entry: str) -> int:
        try:
            with open(os.path.join(entry, '.size')) as f:
                return int(f.read())
        except (FileNotFoundError, ValueError):
            return 0

    @contextmanager
    def _total_file(self) -> Iterator[int]:
        import fcntl
        fd = os.open(os.path.join(self.root, '.total'), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)

    def _add_total(self, delta: int) -> None:
        if not delta:
            return
        with self._total_file() as fd:
            raw = os.pread(fd, 64, 0)
            if raw:  # no total yet: the next eviction check computes it from scratch
                os.ftruncate(fd, 0)
                os.pwrite(fd, str(max(0, int(raw) + delta)).encode(), 0)

    def _entries(self) -> list:
        return [
            os.path.join(self.root, name) for name in os.listdir(self.root)
            if self.ENTRY_NAME.match(name) and os.path.isdir(os.path.join(self.root, name))
        ]

    def _total(self) -> int:
        """The cache's total size, from ``.total`` (computed once by a scan when missing)."""
        with self._total_file() as fd:
            raw = os.pread(fd, 64, 0)
            if raw:
                return int(raw)
            total = 0
            for entry in self._entries():
                size = self._recorded_size(entry)
                if not size:
                    size = _tree_size(entry)
                    with open(os.path.join(entry, '.size'), 'w') as f:
                        f.write(str(size))
                total += size
            os.pwrite(fd, str(total).encode(), 0)
            return total

    def make_room(self, current: str, incoming: int) -> None:
        """Evict least-recently-used entries until ``incoming`` more bytes fit the cap.

        Under the cap this reads one counter and takes no exclusive lock. Over it, unpinned entries are evicted
        down to ``LOW_WATERMARK`` of the cap; entries some live process pinned, a remote output dir's run logs (they
        exist nowhere else) and ``current`` are never removed. Evicted entries are renamed aside under the lock
        and deleted after it is released. If what is left is all in use, the download proceeds over the cap with
        a warning rather than failing the run.
        """
        limit = self._limit()
        if not limit or not incoming:
            return
        os.makedirs(self.root, exist_ok=True)
        if self._total() + incoming <= limit:
            return
        trash = []
        with self._lock(exclusive=True):
            sizes = {path: self._recorded_size(path) or _tree_size(path) for path in self._entries()}
            total = sum(sizes.values())
            target = int(limit * self.LOW_WATERMARK) - incoming

            def last_used(path):
                stamp = os.path.join(path, '.last_used')
                return os.path.getmtime(stamp) if os.path.exists(stamp) else 0

            candidates = [
                p for p in sizes
                if os.path.abspath(p) != os.path.abspath(current) and not os.path.isdir(os.path.join(p, 'runlevel'))
            ]
            for path in sorted(candidates, key=last_used):
                if total <= target:
                    break
                fd = os.open(os.path.join(path, '.inuse'), os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    if not _try_flock(fd):
                        continue  # pinned by a live process
                    # A unique name: a killed evictor's leftover (same pid after a restart) must not collide.
                    # The entry's lock files stay (0 bytes): a reader may hold one while waiting to pin.
                    aside = tempfile.mkdtemp(prefix=f'.evicted-{os.path.basename(path)}-', dir=self.root)
                    os.rename(path, os.path.join(aside, 'entry'))
                    trash.append(aside)
                    total -= sizes[path]
                finally:
                    os.close(fd)
            with self._total_file() as fd:
                os.ftruncate(fd, 0)
                os.pwrite(fd, str(total).encode(), 0)
            # Leftovers of a killed evictor: collected under the lock, so no live evictor's dir is among them.
            trash += [os.path.join(self.root, n) for n in os.listdir(self.root) if n.startswith('.evicted-')]
        for path in set(trash):
            shutil.rmtree(path, ignore_errors=True)
        if total + incoming > limit:
            from .logger import get_logger
            get_logger().warning(f'Remote cache {self.root} holds {total / 2**30:.1f} GiB, over '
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

    @staticmethod
    def _drop_partials(cache: str) -> None:
        """Remove temp files a crashed transfer left (``*.part`` beside the stamps). Call under the entry lock."""
        for root, _, names in os.walk(f'{cache}.stamps'):
            for name in names:
                if name.endswith('.part'):
                    try:
                        os.unlink(os.path.join(root, name))
                    except FileNotFoundError:
                        pass

    @staticmethod
    def _land(target: str, stamp_file: str, stamp: str, tmp: str) -> None:
        # The data first, then its stamp: an object is only ever taken as cached once its bytes are in place.
        os.replace(tmp, target)
        with open(tmp, 'w') as f:
            f.write(stamp)
        os.replace(tmp, stamp_file)

    def materialize(self, fs, items: Sequence[tuple], cache: str) -> None:
        """Bring every ``(obj, info, rel)`` up to date in ``cache``, transferring concurrently.

        Objects up to two chunks go through batched ``fs.get`` calls (``TWINKLE_STORAGE_MAX_FILES`` at a time);
        larger ones are fetched as ``TWINKLE_STORAGE_MAX_CONCURRENCY`` parallel byte ranges, which works with every
        s3fs version (s3fs's own chunked ``get_file`` needs s3fs >= 2026.3, whose fsspec pin conflicts with
        ``datasets <= 4.8``). Each object lands as soon as it is complete (temp file + ``os.replace``, so mmap
        readers keep their old inode; then its stamp): a failed read keeps what it already fetched, the next one
        resumes from there, and the extra disk at any time is one batch, not the whole new version.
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
            batch = _max_files()
            for i in range(0, len(small), batch):
                group = small[i:i + batch]
                error = None
                try:
                    fs.get([p[0] for p in group], [p[5] for p in group], batch_size=batch)
                except BaseException as e:  # noqa: BLE001 -- land what completed, then re-raise
                    error = e
                resized = []
                for obj, info, target, stamp_file, stamp, tmp in group:
                    size = info.get('size')
                    if not os.path.exists(tmp):
                        if error is None:
                            raise OSError(f'{obj}: the download left no file behind')
                        continue
                    if size is None or os.path.getsize(tmp) == size:
                        if size is not None or error is None:
                            self._land(target, stamp_file, stamp, tmp)
                    elif error is None:
                        resized.append(obj)
                if error is not None:
                    raise error
                if resized:
                    raise OSError(f'{len(resized)} object(s) changed size while being read (e.g. {resized[0]}); '
                                  'retry once the writer finished.')
            for obj, info, target, stamp_file, stamp, tmp in large:
                self.get_ranges(fs, obj, int(info['size']), tmp, chunksize)
                self._land(target, stamp_file, stamp, tmp)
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
                for data in fs.cat_ranges([obj] * len(batch), batch, ends, batch_size=len(batch), on_error='raise'):
                    # fsspec <= 2026.2 ignores on_error and returns a failed range as its exception object.
                    if isinstance(data, BaseException):
                        raise data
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
    def write_lease(self, path: str, markers: Sequence[str] = (), *, collective: bool = True) -> WriteLease:
        """See :meth:`Storage.write_lease`. ``collective=False`` for single-writer sidecars (``write_dir``)."""
        lease = error = None
        if collective and any(self.same_dir(t, path) for t in self.pending_targets()):
            # An earlier background save of this target must be sealed first: its late seal would otherwise
            # publish a manifest over this save's in-progress marker. Every rank has the same pending saves.
            self.uploads.seal_all()
        try:
            staging, fd = _new_staging_dir(get_config().staging == 'memory')
            lease = WriteLease(staging, path, markers=markers, storage=self, staging_fd=fd)
            if collective and _dist_rank() == 0:
                # Before any rank uploads (the collective below orders it): an overwritten checkpoint must not
                # keep the old manifest -- a cut-off overwrite would still look complete -- and the save is marked
                # as this version's, in progress, until its own manifest lands. The old manifest is kept on the
                # lease, so a save that fails before anything was uploaded puts the old checkpoint back.
                target = self._fs_path(path).rstrip('/')
                try:
                    lease._previous_manifest = self._fs.cat_file(f'{target}/{MANIFEST}')
                except FileNotFoundError:
                    lease._previous_manifest = None
                # What an earlier save of this name left: at seal time, only objects new or rewritten since join
                # the manifest besides the ranks' own files (an ETag comparison, not a clock).
                self._fs.invalidate_cache(target)
                lease._preexisting = {
                    obj.rstrip('/')[len(target):].lstrip('/'): self._version(info)
                    for obj, info in (self._fs.find(target, detail=True) or {}).items()
                    if info.get('type') != 'directory'
                }
                self._fs.pipe_file(f'{target}/{IN_PROGRESS}', b'')
                lease._marked = True
                if lease._previous_manifest is not None:
                    self._fs.rm_file(f'{target}/{MANIFEST}')
        except BaseException as e:  # noqa: BLE001 -- decided across ranks below
            error = e
        if collective:
            # Every rank of a multi-rank save calls this: if any rank cannot stage, all of them raise here,
            # instead of the others waiting in the seal's collective for a rank that already gave up.
            error = WriteLease.gather_outcome(error)
        if error is not None:
            if lease is not None:
                lease.abort(nothing_uploaded=True)
            raise error
        return lease

    def commit_lease(self, lease: WriteLease) -> None:
        try:
            # Any earlier background upload is sealed first, so saves land (and rotate) in order.
            self.uploads.seal_all()
        except BaseException:
            lease.abort(nothing_uploaded=True)  # this save never started on any rank: put the target back
            raise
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
        # s3fs reads a small file whole before sending it and a large one ``max_concurrency`` parts at a time, so
        # the bytes in flight are bounded here: small files go in batches of at most ``_UPLOAD_BATCH_BYTES``,
        # large ones one at a time (s3fs still uploads their parts concurrently).
        small, batch, batch_bytes = [], [], 0
        for local, rel in selected:
            size = os.path.getsize(local)
            if size > _UPLOAD_SMALL_BYTES:
                fs.put(local, f'{remote_root}/{rel}')
                continue
            if batch and (len(batch) >= _max_files() or batch_bytes + size > _UPLOAD_BATCH_BYTES):
                small.append(batch)
                batch, batch_bytes = [], 0
            batch.append((local, rel))
            batch_bytes += size
        if batch:
            small.append(batch)
        for group in small:
            fs.put([local for local, _ in group], [f'{remote_root}/{rel}' for _, rel in group], batch_size=len(group))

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
        key = self._cache_key(path)
        entry = self.cache.entry(key)
        if not fs.isdir(fs_path):
            # A single object (a media file, one jsonl) materializes as one file, so
            # the yielded local path replaces the URL itself.
            rel = os.path.basename(fs_path)

            def list_one():
                if not fs.exists(fs_path):
                    raise FileNotFoundError(f'{path}: no such object.')
                return [(fs_path, fs.info(fs_path), rel)], None

            if require:
                raise FileNotFoundError(f'{path} is a single object, not a checkpoint directory.')
            cache = self.cache.fetch(fs, key, 'tree', list_one)
            try:
                yield os.path.join(cache, rel)
            finally:
                self.cache.unpin(entry)
            return

        def list_tree():
            # Under the entry lock (see RemoteCache.fetch): a listing -- and the completeness check on it -- never
            # outlives a newer one's download.
            manifest = self._check_complete(path, require) if require else self._usable_manifest(path)
            fs.invalidate_cache(fs_path)
            listed, in_progress = {}, False
            for obj, info in (fs.find(fs_path, detail=True) or {}).items():
                rel = obj.rstrip('/')[len(fs_path):].lstrip('/')
                in_progress = in_progress or rel == IN_PROGRESS
                if rel and info.get('type') != 'directory' and not _is_internal(rel):
                    listed[rel] = (obj, info)
            if manifest is None and in_progress:
                # Every read, not only a resume: weights-only loads and hub pushes must not take a half-written
                # save either.
                raise FileNotFoundError(f'{path} is incomplete: its save started but never finished '
                                        f'(no {MANIFEST}).')
            if manifest is not None:
                # A sealed checkpoint is exactly what its manifest lists: objects left by an earlier, larger save
                # under the same name are neither fetched nor kept, and a missing or resized file is refused.
                bad = sorted(rel for rel, size in manifest['files'].items()
                             if rel not in listed or (size is not None and listed[rel][1].get('size') != size))
                if bad:
                    raise FileNotFoundError(f'{path} is incomplete: {len(bad)} file(s) its manifest lists are '
                                            f'missing or changed (e.g. {bad[:3]}).')
                listed = {rel: listed[rel] for rel in manifest['files']}
            remote = {rel: info for rel, (_, info) in listed.items()}
            wanted = [(obj, info, rel) for rel, (obj, info) in listed.items()
                      if _pattern_allows(rel, allow_patterns, ignore_patterns)]
            return wanted, remote

        cache = self.cache.fetch(fs, key, 'tree', list_tree)
        try:
            yield cache
        finally:
            self.cache.unpin(entry)

    def _check_complete(self, path: str, require: Sequence[str]) -> dict | None:
        """Refuse an incomplete checkpoint before reading it: the manifest must exist and list ``require``.

        A checkpoint saved before manifests existed (no manifest, no in-progress marker) is accepted on its
        ``require`` files alone, with a warning.
        """
        fs_path = self._fs_path(path).rstrip('/')
        try:
            manifest = self.read_manifest(path)
        except ManifestError as e:
            raise FileNotFoundError(f'{path} is not resumable: {e}') from e
        if manifest is None:
            if self._fs.exists(f'{fs_path}/{IN_PROGRESS}'):
                raise FileNotFoundError(f'{path} is incomplete: its save started but never finished '
                                        f'(no {MANIFEST}).')
            missing = [m for m in require if not self._fs.exists(f'{fs_path}/{m}')]
            if missing:
                raise FileNotFoundError(f'{path} is incomplete: no {MANIFEST} and {missing} missing (a save still '
                                        'in flight, or a partial upload that was never sealed).')
            from .logger import get_logger
            get_logger().warning(f'{path} has no {MANIFEST} (saved by an older twinkle); trusting its markers.')
            return None
        missing = [m for m in require if m not in manifest['files']]
        if missing:
            raise FileNotFoundError(f'{path}: its manifest does not list {missing}; it is not a checkpoint this '
                                    'load can resume from.')
        return manifest

    def _usable_manifest(self, path: str) -> dict | None:
        """The manifest when one is usable; plain reads (not resumes) tolerate a missing or unusable one."""
        try:
            return self.read_manifest(path)
        except ManifestError:
            return None

    def download_file(self, path: str) -> str:
        fs = self._fs
        fs_path = self._fs_path(path).rstrip('/')
        rel = os.path.basename(fs_path)
        key = self._cache_key(path)
        cache = self.cache.fetch(fs, key, 'files', lambda: ([(fs_path, fs.info(fs_path), rel)], None))
        # The caller uses the path after this returns: convert the read's pin into the entry's hold.
        self.cache.hold(self.cache.entry(key))
        self.cache.unpin(self.cache.entry(key))
        return os.path.join(cache, rel)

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

    #: how often a seal re-lists after writing its manifest, to take in a sidecar that landed meanwhile
    _MANIFEST_SETTLE_ROUNDS = 3

    def _list_objects(self, fs_path: str) -> dict:
        """Every object under ``fs_path`` (fresh, not from fsspec's listing cache): relative path -> info."""
        self._fs.invalidate_cache(fs_path)
        listed = {}
        for obj, info in (self._fs.find(fs_path, detail=True) or {}).items():
            rel = obj.rstrip('/')[len(fs_path):].lstrip('/')
            if rel and info.get('type') != 'directory':
                listed[rel] = info
        return listed

    @staticmethod
    def _version(info: dict) -> tuple:
        """An object's version: its ETag and its time (a rewrite with identical bytes keeps the ETag, not the time)."""
        return str(info.get('ETag') or info.get('etag') or info.get('size')), _info_mtime_ns(info)

    def read_manifest(self, path: str) -> dict | None:
        fs_path = f'{self._fs_path(path).rstrip("/")}/{MANIFEST}'
        try:
            raw = self._fs.cat_file(fs_path)
        except FileNotFoundError:
            return None
        try:
            manifest = json.loads(raw)
        except ValueError as e:
            raise ManifestError(f'{path}: unreadable {MANIFEST}') from e
        if not isinstance(manifest, dict) or manifest.get('version') != _MANIFEST_VERSION \
                or not isinstance(manifest.get('files'), dict):
            raise ManifestError(
                f'{path}: {MANIFEST} version {manifest.get("version") if isinstance(manifest, dict) else None!r} '
                f'is not supported (expected {_MANIFEST_VERSION})')
        return manifest

    def _upload_manifest(self, lease: WriteLease, files: dict) -> None:
        """Write the manifest from the bucket itself: what this save put under the target, at the sizes stored.

        That is every rank's gathered file, plus anything another writer added while the save was unsealed (a
        sidecar from rank 0, another rank or the driver process) -- told apart from objects an earlier save of the
        same name left behind by their ETag, recorded when this save started.
        """
        target = self._fs_path(lease.target).rstrip('/')
        listed = self._list_objects(target)
        missing = sorted(set(files) - set(listed))
        if missing:
            raise OSError(f'{lease.target}: {len(missing)} file(s) the ranks uploaded are not in the bucket '
                          f'(e.g. {missing[:3]}); the checkpoint is left without a manifest.')
        gathered = set(files)

        def belongs(rel, info):
            return not _is_internal(rel) and (rel in gathered or lease._preexisting.get(rel) != self._version(info))

        files = {rel: int(info.get('size') or 0) for rel, info in listed.items() if belongs(rel, info)}
        # ``seq`` breaks ties between saves sealed within the same second (object times have 1 s resolution).
        manifest = {'version': _MANIFEST_VERSION, 'seq': time.time_ns(), 'files': dict(sorted(files.items()))}
        for _ in range(self._MANIFEST_SETTLE_ROUNDS):
            self._fs.pipe_file(f'{target}/{MANIFEST}', json.dumps(manifest).encode())
            # A sidecar landing between the listing and this write would be missing from the manifest (or, if it
            # replaced a listed file, recorded at the old size): list again and settle on what is there now.
            current = {
                rel: int(info.get('size') or 0)
                for rel, info in self._list_objects(target).items() if belongs(rel, info)
            }
            if current == manifest['files']:
                break
            manifest['files'] = dict(sorted(current.items()))
        else:
            self._fs.pipe_file(f'{target}/{MANIFEST}', json.dumps(manifest).encode())  # what the last listing saw
        # The seal's own server time orders saves; recorded inside, so extending the manifest later keeps the order.
        manifest['sealed_ns'] = _info_mtime_ns(self._fs.info(f'{target}/{MANIFEST}'))
        self._fs.pipe_file(f'{target}/{MANIFEST}', json.dumps(manifest).encode())
        try:
            self._fs.rm_file(f'{target}/{IN_PROGRESS}')
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001 -- the checkpoint is complete: reads trust the manifest
            from .logger import get_logger
            get_logger().warning(f'{lease.target}: could not remove {IN_PROGRESS} ({e}); the checkpoint is complete.')

    def _unmark(self, lease: WriteLease) -> None:
        target = self._fs_path(lease.target).rstrip('/')
        try:
            if lease._previous_manifest is not None:
                self._fs.pipe_file(f'{target}/{MANIFEST}', lease._previous_manifest)
            self._fs.rm_file(f'{target}/{IN_PROGRESS}')
        except FileNotFoundError:
            pass
        lease._marked = False

    #: how far above a ``write_dir`` target a sealed checkpoint's manifest is looked for (ckpt/converted/default)
    _MANIFEST_DEPTH = 3

    def _extend_manifest(self, lease: WriteLease) -> None:
        """Add a single writer's files to the checkpoint they landed in, at their stored sizes.

        Sealed (a manifest, no marker): the manifest gains them. Unsealed (the in-progress marker): nothing to do,
        the save's seal lists them from the bucket. Neither: not a checkpoint of this version.
        """
        files = dict(lease._staged_files())
        if not files:
            return
        base = self._fs_path(lease.target).rstrip('/')
        prefix = ''
        for _ in range(self._MANIFEST_DEPTH):
            if self._fs.exists(f'{base}/{IN_PROGRESS}'):
                return  # unsealed: its seal records these files
            try:
                manifest = self.read_manifest(self._url(base))
            except ManifestError:
                return  # an unusable manifest stays as it is: the checkpoint is not resumable either way
            if manifest is not None:
                manifest['files'].update({f'{prefix}{rel}': size for rel, size in files.items()})
                self._fs.pipe_file(f'{base}/{MANIFEST}', json.dumps(manifest).encode())
                if self._fs.exists(f'{base}/{IN_PROGRESS}'):
                    # A re-save started between the check and the write: do not leave the old manifest standing.
                    self._fs.rm_file(f'{base}/{MANIFEST}')
                return
            if '/' not in base:
                return
            base, leaf = base.rsplit('/', 1)
            prefix = f'{leaf}/{prefix}'

    def checkpoint_states(self, output_dir: str, names: 're.Pattern', current: str) -> list:
        """Remote checkpoint directories, classified from their manifest and their objects' server-side times.

        - manifest: complete, ordered by when the manifest landed (the save's last object);
        - unusable manifest: left alone (neither counted nor removed);
        - in-progress marker, no manifest: this version's unfinished save -- crashed (removable) when its newest
          object predates the current save's first one, else possibly another rank's in-flight upload;
        - neither: saved before manifests existed -- complete when it has one of ``_LEGACY_MARKERS`` (ordered by
          its newest object), else an old crashed upload, removable on the same time rule.
        """
        states, started = [], None
        for entry in self.iterdir(output_dir):
            if not entry.is_dir or not names.fullmatch(entry.name):
                continue
            is_current = self.same_dir(entry.path, current)
            try:
                manifest = self.read_manifest(entry.path)
            except ManifestError:
                continue
            if manifest is not None:
                sealed = manifest.get('sealed_ns')
                if sealed is None:
                    sealed = _info_mtime_ns(self._fs.info(f'{self._fs_path(entry.path).rstrip("/")}/{MANIFEST}'))
                order = (int(sealed), int(manifest.get('seq') or 0))
                states.append(CheckpointState(entry.name, entry.path, complete=True, order=order))
                continue
            if is_current:
                continue
            files = self.list_files(entry.path)
            if not files:
                continue
            newest = max(files.values())
            if IN_PROGRESS not in files and any(m in files for m in _LEGACY_MARKERS):
                states.append(CheckpointState(entry.name, entry.path, complete=True, order=(newest, 0)))
                continue
            if started is None:
                current_files = self.list_files(current)
                started = min(current_files.values()) if current_files else 0
            states.append(
                CheckpointState(entry.name, entry.path, complete=False, order=(newest, 0), crashed=newest < started))
        return states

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

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared checkpoint storage workflows for both client protocols.

Handlers bind backend arguments and construct Tinker or Twinkle responses.
The checkpoint manager owns names, token-scoped paths, metadata and publication.

Both checkpoint kinds stage files before publishing a version link and
committing the run metadata. Unnamed sampler saves publish an ephemeral URI that points directly to its version.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from filelock import FileLock

from twinkle import get_logger
from twinkle.hub import HubOperation
from twinkle.protocol.types.training import Checkpoint, CheckpointsListResponse, ParsedCheckpointTwinklePath
from twinkle.utils.parallel import acquire_lock, release_lock
from twinkle.utils.storage import is_remote_url
from twinkle_server.config.env_propagation import CHECKPOINT_STORAGE_LIMIT_ENV
from twinkle_server.exceptions import RequestRejectedError, ResourceQuotaExceededError
from twinkle_server.telemetry.tracing import traced_operation
from .paths import (CHECKPOINT_INFO_FILENAME, SAVE_DIR_POINTER_KEY, TRAIN_RUN_INFO_FILENAME, ensure_inside,
                    validate_user_path)
from .versions import CheckpointPin, reclaim_retired_versions, retire_version
from .training_run_manager import TrainingRunManager

logger = get_logger()


async def await_checkpoint_io(pending):
    """Hold filesystem resources until their owner has finished using them."""
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not pending.cancelled() and (error := pending.exception()) is not None:
            logger.warning('Checkpoint I/O failed during cancellation (%s)', type(error).__name__)
        raise


async def _checkpoint_io(operation, *args):
    pending = asyncio.create_task(asyncio.to_thread(operation, *args))
    return await await_checkpoint_io(pending)


def _checkpoint_lock(directory: Path) -> FileLock:
    return FileLock(str(directory / '.save.lock'), thread_local=False)


def _persistent_size(record: dict[str, Any]) -> int:
    if record.get('ephemeral'):
        return 0
    size = record['size_bytes']
    if type(size) is not int or size < 0:
        raise ValueError('Invalid checkpoint size in metadata.')
    return size


@asynccontextmanager
async def _hold_checkpoint_lock(directory: Path):
    lock = _checkpoint_lock(directory)
    try:
        while not await _checkpoint_io(acquire_lock, lock, False):
            await asyncio.sleep(0.05)
        yield
    finally:
        await _checkpoint_io(release_lock, lock)


@asynccontextmanager
async def _hold_checkpoint_read_lock(directory: Path):
    # The Unix FileLock used by saves and deletes takes an exclusive flock
    # on this same file. Shared locks let multiple sampler requests run.
    try:
        import fcntl
    except ImportError:
        async with _hold_checkpoint_lock(directory):
            yield
        return

    resources = ExitStack()

    def open_lock():
        return resources.enter_context((directory / '.save.lock').open('a+'))

    try:
        with traced_operation('checkpoint.read_lock'):
            lock = await _checkpoint_io(open_lock)
            while True:
                try:
                    await _checkpoint_io(fcntl.flock, lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
        yield
    finally:
        await _checkpoint_io(resources.close)


@asynccontextmanager
async def hold_checkpoint_for_read(checkpoint_dir: str | Path, *, physical_path: str | None = None):
    """Resolve the live name while preventing replacement or deletion during the read."""
    path = Path(checkpoint_dir)
    source = Path(physical_path) if physical_path is not None else path
    if os.name == 'nt' and physical_path is not None:
        # The forwarding controller already owns the exclusive fallback lock.
        yield await asyncio.to_thread(source.resolve, strict=True)
        return
    async with _hold_checkpoint_read_lock(path.parent):
        yield await asyncio.to_thread(source.resolve, strict=True)


@dataclass(frozen=True)
class _ResolvedLoadPath:
    checkpoint_name: str
    checkpoint_dir: str | None = None

    @property
    def managed_directory(self) -> str | None:
        if self.checkpoint_dir is None:
            return None
        return str(Path(self.checkpoint_dir) / self.checkpoint_name)


class _CheckpointWeightSaver(Protocol):
    """Backend callback writes weights into ``output_dir / name``."""

    def __call__(self, *, name: str, output_dir: str) -> Awaitable[str | None]:
        ...


class _CheckpointFiles:
    """Filesystem publication and rollback for one save.

    The public checkpoint path is a link to an immutable physical version.
    Keep its previous target until the caller commits the run metadata. A
    failure before that commit restores the old link.
    Staging-directory lifetime and save serialization belong to the caller.
    """

    def __init__(self, save_dir: Path, staging_dir: Path, name: str, version_id: str):
        self.staged_checkpoint = staging_dir / name
        self.checkpoint_path = save_dir / name
        self._save_dir = save_dir
        self._version_dir = save_dir / '.versions' / version_id
        self._version_dir.parent.mkdir(exist_ok=True)
        self._previous_link = self.checkpoint_path.readlink() if self.checkpoint_path.is_symlink() else None
        if self._previous_link is None and self.checkpoint_path.exists():
            raise RequestRejectedError(f'Checkpoint name is occupied by an unmanaged path: {name}')
        self._previous_version = self.checkpoint_path.resolve() if self._previous_link is not None else None
        self._new_link = staging_dir / '.new'
        self._link_published = False

    def publish(self, metadata: dict[str, Any]) -> None:
        """Publish the complete weights; retain a backup until metadata commits."""
        metadata_path = self.staged_checkpoint / CHECKPOINT_INFO_FILENAME
        metadata_path.write_text(json.dumps(metadata, indent=2))
        self.staged_checkpoint.rename(self._version_dir)
        self._new_link.symlink_to(os.path.relpath(self._version_dir, self._save_dir), target_is_directory=True)

        self._new_link.replace(self.checkpoint_path)
        self._link_published = True

    def rollback(self) -> None:
        """Restore the previous public path and discard the uncommitted version."""
        if self._link_published:
            if self._previous_link is None:
                self.checkpoint_path.unlink()
            else:
                self._new_link.symlink_to(self._previous_link, target_is_directory=True)
                self._new_link.replace(self.checkpoint_path)
        shutil.rmtree(self._version_dir, ignore_errors=True)

    def cleanup_obsolete(self) -> None:
        """After commit, retire the replaced named version."""
        previous = self._previous_version
        versions_dir = self._version_dir.parent.resolve()
        if previous is not None and previous.parent == versions_dir:
            still_referenced = any(path.is_symlink() and path.resolve() == previous
                                   for path in self._save_dir.iterdir())
            if not still_referenced:
                retire_version(previous)


class CheckpointManager:
    """Token-scoped checkpoint storage shared by both client protocols."""

    path_prefix = 'twinkle://'

    def __init__(self, token: str, training_run_manager: TrainingRunManager):
        """
        Initialize the manager with a user token.

        Args:
            token: User's authentication token for directory isolation
            training_run_manager: Associated training run manager
        """
        self.token = token
        self.training_run_manager = training_run_manager

    def get_ckpt_dir(self, model_id: str, checkpoint_id: str) -> Path:
        """
        Get checkpoint directory with token-based isolation.

        Args:
            model_id: The model identifier
            checkpoint_id: The checkpoint identifier

        Returns:
            Path to checkpoint directory
        """
        model_dir = self.training_run_manager.get_model_dir(model_id)
        return ensure_inside(model_dir, model_dir / checkpoint_id)

    def get_save_dir(self, model_id: str, is_sampler: bool = False) -> str:
        """
        Get save directory with token-based isolation.

        Args:
            model_id: The model identifier
            is_sampler: Whether this is for sampler weights

        Returns:
            String path to save directory
        """
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        save_path = self.training_run_manager.get_model_dir(model_id) / weights_type
        return save_path.as_posix()

    @staticmethod
    def get_ckpt_name(name: str | None) -> str:
        """Generate or normalize checkpoint name."""
        if name:
            # Normalize name to avoid issues with filesystem
            name = re.sub(r'[^\w\-]', '_', name)
            return name
        return datetime.now().strftime('%Y%m%d_%H%M%S')

    def _read_ckpt_info(self, model_id: str, checkpoint_id: str) -> dict[str, Any] | None:
        """
        Read checkpoint metadata from disk.

        Args:
            model_id: The model identifier
            checkpoint_id: The checkpoint identifier

        Returns:
            Dictionary with checkpoint metadata or None if not found
        """
        return self._read_checkpoint_record(self.get_ckpt_dir(model_id, checkpoint_id))

    @staticmethod
    def _read_checkpoint_record(path: Path, *, strict: bool = False) -> dict[str, Any] | None:
        try:
            with (path / CHECKPOINT_INFO_FILENAME).open() as stream:
                return json.load(stream)
        except FileNotFoundError:
            # An unnamed sampler version can be retired after the directory iterator finds it.
            # Persistent links stay stable while the quota lock is held.
            if strict and path.is_symlink():
                raise
        except (OSError, ValueError):
            if strict:
                raise
        return None

    def _published_storage_bytes(self) -> int:
        total = 0
        for run in self.training_run_manager.get_base_dir().iterdir():
            if run.name.startswith('.') or not run.is_dir():
                continue
            directory = run
            registration = run / TRAIN_RUN_INFO_FILENAME
            if registration.is_file():
                record = json.loads(registration.read_text())
                if record.get(SAVE_DIR_POINTER_KEY):
                    directory = self.training_run_manager.get_model_dir(run.name, save_dir=record['save_dir'])
            for kind in ('weights', 'sampler_weights'):
                total += sum(_persistent_size(record)
                             for record in self._checkpoint_records(directory / kind, strict=True))
        return total

    def _quota_lock(self):
        return FileLock(str(self.training_run_manager.get_base_dir() / '.checkpoint-usage.lock'))

    def _check_storage_limit(self, path: Path, size: int, limit: int) -> None:
        previous = self._read_checkpoint_record(path, strict=True) if path.is_symlink() else None
        delta = size - (_persistent_size(previous) if previous else 0)
        if delta <= 0:
            return
        used = self._published_storage_bytes()
        if used + delta > limit:
            raise ResourceQuotaExceededError(
                f'Checkpoint storage limit exceeded: {used} bytes used, {delta} bytes added, '
                f'{limit} bytes allowed. Delete an existing checkpoint to make room.')

    def _build_checkpoint_metadata(self,
                                   model_id: str,
                                   name: str,
                                   checkpoint_path: Path,
                                   is_sampler: bool) -> dict[str, Any]:
        if not validate_user_path(self.token, name):
            raise ValueError(f'Invalid checkpoint name: {name}')
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        checkpoint_type = 'sampler' if is_sampler else 'training'
        checkpoint_id = f'{weights_type}/{name}'
        path = f'{self.path_prefix}{model_id}/{checkpoint_id}'
        run_info = self.training_run_manager._read_info(model_id)
        return Checkpoint(
            checkpoint_id=checkpoint_id,
            checkpoint_type=checkpoint_type,
            time=datetime.now(),
            twinkle_path=path,
            size_bytes=sum(path.stat().st_size for path in checkpoint_path.rglob('*') if path.is_file()),
            base_model=run_info.get('base_model'),
            is_lora=run_info.get('is_lora', False),
            lora_rank=run_info.get('lora_rank'),
            train_unembed=run_info.get('train_unembed'),
            train_mlp=run_info.get('train_mlp'),
            train_attn=run_info.get('train_attn'),
            user_metadata=run_info.get('user_metadata')).model_dump(mode='json')

    async def save_training(self, model_id: str, name: str | None,
                            save_weights: _CheckpointWeightSaver, *,
                            snapshot_ready: Callable[[], None] | None = None) -> tuple[str, str | None]:
        name = self.get_ckpt_name(name)
        if snapshot_ready is None:
            return await self._save_transaction(model_id, name, save_weights, is_sampler=False)

        # All ranks in a managed replica share this node's local storage. Only
        # the immutable, complete snapshot crosses the NAS boundary.
        with tempfile.TemporaryDirectory(prefix='twinkle-checkpoint-') as scratch:
            backend_path = await save_weights(name=name, output_dir=scratch)
            snapshot_ready()
            with traced_operation('checkpoint.publish'):
                directory = await _checkpoint_io(self._publish_training_snapshot, model_id, name, Path(scratch) / name)
        uri = f'{self.path_prefix}{model_id}/weights/{name}'
        return uri, directory if backend_path is not None else None

    def _publish_training_snapshot(self, model_id: str, name: str, snapshot: Path) -> str:
        save_dir = Path(self.get_save_dir(model_id))
        save_dir.mkdir(parents=True, exist_ok=True)
        with _checkpoint_lock(save_dir), tempfile.TemporaryDirectory(prefix='.pending-', dir=save_dir) as staging:
            files = _CheckpointFiles(save_dir, Path(staging), name, uuid.uuid4().hex)
            shutil.copytree(snapshot, files.staged_checkpoint)
            self._commit_checkpoint(files, model_id, name, is_sampler=False, ephemeral=False)
        return files.checkpoint_path.as_posix()

    async def save_sampler(self, model_id: str, name: str | None,
                           save_weights: _CheckpointWeightSaver) -> tuple[str, str]:
        """Commit sampler weights without rebinding a previously issued ephemeral URI."""
        explicit_name = self.get_ckpt_name(name) if name else None
        if explicit_name and (explicit_name == 'latest' or re.fullmatch(r'live_[0-9a-f]{32}', explicit_name)):
            raise RequestRejectedError(f'Checkpoint name "{explicit_name}" is reserved for unnamed sampler saves.')
        return await self._save_transaction(model_id, explicit_name, save_weights, is_sampler=True)

    async def _save_transaction(self, model_id: str, name: str | None, save_weights: _CheckpointWeightSaver,
                                *, is_sampler: bool) -> tuple[str, str | None]:
        version_id = uuid.uuid4().hex
        ephemeral = name is None
        name = name or f'live_{version_id}'

        def prepare_directory():
            directory = Path(self.get_save_dir(model_id, is_sampler=is_sampler))
            directory.mkdir(parents=True, exist_ok=True)
            return directory

        with traced_operation('checkpoint.prepare'):
            save_dir = await asyncio.to_thread(prepare_directory)
        async with _hold_checkpoint_lock(save_dir):
            resources = ExitStack()

            def stage_checkpoint():
                staging = resources.enter_context(
                    tempfile.TemporaryDirectory(prefix='.pending-', dir=save_dir, ignore_cleanup_errors=True))
                return _CheckpointFiles(save_dir, Path(staging), name, version_id)

            try:
                with traced_operation('checkpoint.stage'):
                    files = await _checkpoint_io(stage_checkpoint)
                perf = os.environ.get('TWINKLE_PERF') == '1'
                t0 = time.perf_counter() if perf else 0.0
                backend_path = await save_weights(name=name, output_dir=str(files.staged_checkpoint.parent))
                if perf:
                    logger.info('[server][perf] weight-save total %.3fs model=%s ckpt=%s sampler=%s',
                                time.perf_counter() - t0, model_id, name, is_sampler)

                with traced_operation('checkpoint.publish'):
                    await _checkpoint_io(self._commit_checkpoint, files, model_id, name, is_sampler, ephemeral)
            finally:
                await _checkpoint_io(resources.close)
        directory = files.checkpoint_path.as_posix() if is_sampler or backend_path is not None else None
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        return f'{self.path_prefix}{model_id}/{weights_type}/{name}', directory

    def _commit_checkpoint(self, files: _CheckpointFiles, model_id: str, name: str, is_sampler: bool,
                           ephemeral: bool) -> None:
        if not files.staged_checkpoint.is_dir():
            kind = 'sampler' if is_sampler else 'training'
            raise RuntimeError(f'Backend did not materialize the {kind} checkpoint.')
        metadata = self._build_checkpoint_metadata(
            model_id=model_id, name=name, checkpoint_path=files.staged_checkpoint, is_sampler=is_sampler)
        if ephemeral:
            metadata['ephemeral'] = True
        limit = None if ephemeral else os.environ.get(CHECKPOINT_STORAGE_LIMIT_ENV)
        with self._quota_lock() if limit is not None else nullcontext():
            if limit is not None:
                self._check_storage_limit(files.checkpoint_path, metadata['size_bytes'], int(limit))
            try:
                files.publish(metadata)
                # Keep the backup until the run metadata commits.
                self.training_run_manager.set_last_checkpoint(model_id, metadata, is_sampler=is_sampler)
            except BaseException:
                files.rollback()
                raise
        try:
            files.cleanup_obsolete()
            if ephemeral:
                self._retire_live_checkpoints(model_id, files.checkpoint_path)
            reclaim_retired_versions(files.checkpoint_path.parent / '.versions')
        except OSError:
            logger.warning('Could not reclaim a superseded checkpoint after commit', exc_info=True)

    def _retire_live_checkpoints(self, model_id: str, current: Path) -> None:
        directory = current.parent
        versions = (directory / '.versions').resolve()
        for previous in directory.glob('live_*'):
            if previous == current or not previous.is_symlink() or previous.resolve().parent != versions:
                continue
            checkpoint_id = f'sampler_weights/{previous.name}'
            record = self._read_ckpt_info(model_id, checkpoint_id)
            if record and record.get('ephemeral') and record.get('checkpoint_id') == checkpoint_id:
                previous.replace(previous.with_name(f'.retiring-{previous.name}'))

        # Unpublish each old URI before retrying physical reclamation. An open file on
        # shared storage may outlive a sampler request or an earlier publication.
        for pending in directory.glob('.retiring-live_*'):
            if not pending.is_symlink():
                continue
            try:
                self._discard_checkpoint(directory / pending.name.removeprefix('.retiring-'), pending)
                pending.unlink()
            except OSError:
                logger.warning('Could not reclaim retired sampler checkpoint %s', pending.name, exc_info=True)

    def get(self, model_id: str, checkpoint_id: str) -> Checkpoint | None:
        """
        Get checkpoint metadata.

        Args:
            model_id: The model identifier
            checkpoint_id: The checkpoint identifier

        Returns:
            Checkpoint object or None if not found
        """
        data = self._read_ckpt_info(model_id, checkpoint_id)
        if not data:
            return None
        return Checkpoint.model_validate(data)

    def _checkpoint_records(self, weight_dir: Path, *, strict: bool = False) -> Iterator[dict[str, Any]]:
        if not weight_dir.is_dir():
            return
        for path in weight_dir.iterdir():
            if path.name.startswith('.') or not path.is_symlink():
                continue
            checkpoint_id = f'{weight_dir.name}/{path.name}'
            path = ensure_inside(weight_dir, path)
            data = self._read_checkpoint_record(path, strict=strict)
            if data and data.get('checkpoint_id') == checkpoint_id:
                yield data

    def list_checkpoints(self, model_id: str) -> CheckpointsListResponse | None:
        """List published checkpoints in creation order, excluding internal aliases."""
        run_dir = self.training_run_manager.get_model_dir(model_id)
        if not run_dir.is_dir():
            return None
        checkpoints = [
            Checkpoint.model_validate(data)
            for kind in ('weights', 'sampler_weights')
            for data in self._checkpoint_records(run_dir / kind)
        ]
        checkpoints.sort(key=lambda ckpt: ckpt.time)
        return CheckpointsListResponse(checkpoints=checkpoints, cursor=None)

    def delete(self, model_id: str, checkpoint_id: str) -> bool:
        """Remove a checkpoint and refresh only its kind's last-checkpoint pointer.

        Checkpoint links own versions under .versions. Missing checkpoints and paths that are
        not a real checkpoint all return False.
        """
        kind, _, name = checkpoint_id.partition('/')
        if kind not in ('weights', 'sampler_weights') or not name or name.startswith('.') or '/' in name or '..' in name:
            return False
        try:
            ckpt_dir = self.get_ckpt_dir(model_id, checkpoint_id)
        except ValueError:
            return False
        if not ckpt_dir.parent.is_dir():
            return False
        with _checkpoint_lock(ckpt_dir.parent):
            return self._delete_checkpoint(model_id, checkpoint_id, ckpt_dir=ckpt_dir)

    def _delete_checkpoint(self, model_id: str, checkpoint_id: str, *, ckpt_dir: Path) -> bool:
        pending = ckpt_dir.with_name(f'.deleting-{ckpt_dir.name}')
        if not pending.is_symlink():
            if not ckpt_dir.is_symlink() or ckpt_dir.resolve().parent != (ckpt_dir.parent / '.versions').resolve():
                return False
            metadata = self._read_ckpt_info(model_id, checkpoint_id)
            if not metadata or metadata.get('checkpoint_id') != checkpoint_id:
                return False
        with self._quota_lock() if os.environ.get(CHECKPOINT_STORAGE_LIMIT_ENV) is not None else nullcontext():
            self._discard_checkpoint(ckpt_dir, pending)
            self._refresh_checkpoint_pointer(model_id, ckpt_dir.parent)
            pending.unlink()
        return True

    def _discard_checkpoint(self, public: Path, pending: Path) -> None:
        """Unpublish the chosen version. A marker preserves the target for retries."""
        target = ensure_inside(public.parent, (pending if pending.is_symlink() else public).resolve())
        if target.parent != (public.parent / '.versions').resolve():
            raise ValueError('Invalid checkpoint version deletion target')
        if not pending.is_symlink():
            public.replace(pending)
        elif public.is_symlink() and public.resolve() == target:
            public.unlink()
        retire_version(target)

    def _refresh_checkpoint_pointer(self, model_id: str, weight_dir: Path) -> None:
        records = self._checkpoint_records(weight_dir)
        latest = max(records, key=lambda record: datetime.fromisoformat(record['time']), default=None)
        self.training_run_manager.set_last_checkpoint(model_id, latest, is_sampler=weight_dir.name == 'sampler_weights')

    def parse_path(self, path: str) -> ParsedCheckpointTwinklePath | None:
        """
        Parse a path into its components.

        Args:
            path: The path string (e.g., twinkle://model_id/weights/name)

        Returns:
            ParsedCheckpointPath or None if invalid format
        """
        if not path.startswith(self.path_prefix):
            return None
        parts = path[len(self.path_prefix):].split('/')
        if len(parts) != 3 or not parts[0] or not parts[2]:
            return None
        if parts[1] not in ['weights', 'sampler_weights']:
            return None
        checkpoint_type = 'training' if parts[1] == 'weights' else 'sampler'
        return ParsedCheckpointTwinklePath(
            path=path,
            twinkle_path=path,
            training_run_id=parts[0],
            checkpoint_type=checkpoint_type,
            checkpoint_id='/'.join(parts[1:]),
        )

    def get_weights_info(self, checkpoint_path: str) -> dict[str, Any] | None:
        """Read local or Hub checkpoint metadata; unavailable weights return None."""
        if is_remote_url(checkpoint_path):
            return None
        if not checkpoint_path.startswith(self.path_prefix):
            return self._get_weights_info_from_hub(checkpoint_path)
        parsed = self.parse_path(checkpoint_path)
        if parsed is None:
            return None
        try:
            ckpt_data = self._read_ckpt_info(parsed.training_run_id, parsed.checkpoint_id)
        except ValueError:
            return None
        if not ckpt_data or not ckpt_data.get('base_model'):
            return None
        return ckpt_data

    def _get_weights_info_from_hub(self, hub_model_id: str) -> dict[str, Any] | None:
        """
        Download and parse checkpoint_metadata.json from hub.

        Args:
            hub_model_id: The hub model ID (e.g., 'user/model-name')

        Returns:
            Checkpoint metadata, or None if unavailable.
        """
        try:
            # Download only the checkpoint_metadata.json file from hub
            local_dir = HubOperation.download_model(
                hub_model_id, allow_patterns=[CHECKPOINT_INFO_FILENAME], token=self.token)

            # Read and parse the metadata
            metadata_path = os.path.join(local_dir, CHECKPOINT_INFO_FILENAME)
            if not os.path.exists(metadata_path):
                return None

            with open(metadata_path) as f:
                ckpt_data = json.load(f)

            if not ckpt_data.get('base_model'):
                return None

            return ckpt_data

        except Exception:
            return None

    def sampling_training_id(self, adapter_uri: str) -> str | None:
        """Identify a published checkpoint in this caller’s own training directory."""
        parsed = self.parse_path(adapter_uri)
        if parsed is None:
            return None
        try:
            checkpoint = self.get(parsed.training_run_id, parsed.checkpoint_id)
        except ValueError:
            return None
        return parsed.training_run_id if checkpoint is not None else None

    def parse_adapter_uri(self, adapter_uri: str) -> tuple[str, str]:
        """Return the run ID and sampler backend path.

        Sampler URIs resolve to physical versions so overwrites bypass path caches.
        Training URIs keep their public paths. External paths pass through.
        """
        if not adapter_uri.startswith(self.path_prefix):
            if is_remote_url(adapter_uri):
                raise ValueError(
                    f'object-store checkpoint paths are not supported server-side: '
                    f'{adapter_uri}. The server stores checkpoints on local disk and hands out '
                    'twinkle:// URIs; write to oss:// / s3:// from a local/ray run instead.')
            return 'default', adapter_uri

        parsed = self.parse_path(adapter_uri)
        if not parsed:
            raise RequestRejectedError(f'Invalid checkpoint URI: {adapter_uri}')

        checkpoint_dir = self.get_ckpt_dir(parsed.training_run_id, parsed.checkpoint_id)
        if parsed.checkpoint_type == 'sampler':
            checkpoint_dir = checkpoint_dir.resolve()
        return parsed.training_run_id, str(checkpoint_dir)

    @asynccontextmanager
    async def hold_adapter_uri(self, adapter_uri: str, *, physical_path: str | None = None):
        parsed = self.parse_path(adapter_uri)
        if parsed is None:
            yield self.parse_adapter_uri(adapter_uri)[1], False
            return
        path = self.get_ckpt_dir(parsed.training_run_id, parsed.checkpoint_id)
        async with AsyncExitStack() as stack:
            try:
                resolved = await stack.enter_async_context(hold_checkpoint_for_read(path, physical_path=physical_path))
            except FileNotFoundError as error:
                raise RequestRejectedError(f'Checkpoint directory does not exist for {adapter_uri}') from error
            yield str(resolved), True

    def resolve_load_path(self, path: str) -> _ResolvedLoadPath:
        """Resolve a managed URI to its verified directory or pass an external model name through."""
        if not path.startswith(self.path_prefix):
            if is_remote_url(path):
                raise ValueError(
                    f'object-store checkpoint paths are not supported server-side: {path}. '
                    'The server stores checkpoints on local disk and hands out twinkle:// URIs; '
                    'load from oss:// / s3:// in a local/ray run instead.')
            return _ResolvedLoadPath(path)

        parsed = self.parse_path(path)
        if not parsed:
            raise ValueError(f'Invalid {self.path_prefix} path format: {path}')

        training_run_id = parsed.training_run_id
        checkpoint_id = parsed.checkpoint_id
        checkpoint_name = checkpoint_id.split('/')[-1]
        if not self.get(training_run_id, checkpoint_id):
            raise ValueError(f'Checkpoint not found or access denied: {path}')

        checkpoint_dir = self.get_ckpt_dir(training_run_id, checkpoint_id).parent
        if not checkpoint_dir.exists():
            raise ValueError(f'Checkpoint directory not found: {checkpoint_dir}')

        return _ResolvedLoadPath(checkpoint_name, checkpoint_dir.as_posix())

    def resolve_checkpoint_dir(self, path: str) -> str:
        """Resolve a full directory for resume/upload; preserve external paths.

        ``resolve_load_path`` supplies parent/name arguments to model.load.
        Resume and upload instead consume the full checkpoint directory.
        Sampler caching uses ``parse_adapter_uri`` to resolve version symlinks.
        """
        # A hub repo id never reaches this method: the resume route downloads it itself
        # (twinkle_handlers) and the upload holder only passes managed or filesystem paths.
        return self.resolve_load_path(path).managed_directory or path

    def record_hub_upload(self, training_run_id: str, hub_model_id: str, revision: str | None) -> None:
        """Note a published checkpoint on its training run, so run listings say where it went."""
        metadata = {'hub_model_id': HubOperation.remove_source_type(hub_model_id)}
        if revision:
            metadata['hub_revision'] = revision
        self.training_run_manager.update_user_metadata(training_run_id, metadata)

    @contextmanager
    def hold_upload_dir(self, path: str):
        """Keep an upload's selected version alive until the transfer thread finishes."""
        if path.startswith(self.path_prefix):
            directory = Path(self.resolve_checkpoint_dir(path))
            weight_dir = directory.parent
        else:
            directory = Path(path)
            target = directory.resolve(strict=True)
            ensure_inside(self.training_run_manager.get_base_dir(), target)
            if target.parent.name != '.versions':
                yield str(target)
                return
            weight_dir = target.parent.parent

        with _checkpoint_lock(weight_dir):
            version = directory.resolve(strict=True)
            if version.parent != (weight_dir / '.versions').resolve():
                raise ValueError(f'Expected a managed checkpoint version for {path}')
            pin = CheckpointPin(version)
            pin.acquire()
        try:
            yield str(version)
        finally:
            pin.close()

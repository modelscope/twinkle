# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared checkpoint storage workflows for both client protocols.

Handlers bind backend arguments and construct protocol responses. This manager
owns names, token-scoped paths, metadata and sampler publication. Concrete
managers adapt stored metadata to their Tinker or Twinkle response models.

Both checkpoint kinds stage files before publishing a version link and
committing the run metadata. Sampler saves also support an ephemeral alias.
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
from abc import ABC, abstractmethod
from collections.abc import Awaitable
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from twinkle import get_logger
from twinkle.hub import HubOperation
from twinkle.protocol.types import ResolvedLoadPath
from twinkle_server.exceptions import RequestRejectedError
from twinkle.utils.parallel import FileLock, acquire_lock, release_lock
from twinkle.utils.storage import is_remote_url
from .paths import CHECKPOINT_INFO_FILENAME, ensure_inside, validate_user_path
from .replay import reclaim_retired_versions, retire_version
from .training_run_manager import BaseFileManager, BaseTrainingRunManager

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


async def _commit_in_thread(commit, *args):
    pending = asyncio.get_running_loop().run_in_executor(None, commit, *args)
    return await await_checkpoint_io(pending)


def _checkpoint_lock(directory: Path) -> FileLock:
    return FileLock(str(directory / '.save.lock'))


@asynccontextmanager
async def _hold_checkpoint_lock(directory: Path):
    lock = _checkpoint_lock(directory)
    while not acquire_lock(lock, blocking=False):
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        release_lock(lock)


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

    with (directory / '.save.lock').open('a+') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.05)
        yield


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


class _CheckpointWeightSaver(Protocol):
    """Backend callback writes weights into ``output_dir / name``."""

    def __call__(self, *, name: str, output_dir: str) -> Awaitable[str | None]:
        ...


def _remove_checkpoint_path(path: Path) -> None:
    # Unlink directory symlinks without removing their targets.
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


class _CheckpointFiles:
    """Filesystem publication and rollback for one save.

    The public checkpoint path is a link to an immutable physical version.
    Keep its previous target until the caller commits the run metadata. A
    failure before that commit restores the old link (or legacy directory).
    Staging-directory lifetime and save serialization belong to the caller.
    """

    def __init__(self, save_dir: Path, staging_dir: Path, name: str, version_id: str, live_alias_name: str | None):
        self.staged_checkpoint = staging_dir / name
        self.checkpoint_path = save_dir / name
        self._save_dir = save_dir
        self._version_dir = save_dir / '.versions' / version_id
        self._version_dir.parent.mkdir(exist_ok=True)
        self._previous_version = self.checkpoint_path.resolve() if self.checkpoint_path.exists() else None
        self._backup_path = staging_dir / '.previous'
        self._new_link = staging_dir / '.new'
        self._live_alias = save_dir / live_alias_name if live_alias_name else None
        self._link_published = False

    def publish(self, metadata: dict[str, Any]) -> None:
        """Publish the complete weights; retain a backup until metadata commits."""
        metadata_path = self.staged_checkpoint / CHECKPOINT_INFO_FILENAME
        metadata_path.write_text(json.dumps(metadata, indent=2))
        self.staged_checkpoint.rename(self._version_dir)
        self._new_link.symlink_to(os.path.relpath(self._version_dir, self._save_dir), target_is_directory=True)

        if self.checkpoint_path.is_symlink():
            self._backup_path.symlink_to(os.readlink(self.checkpoint_path), target_is_directory=True)
        elif self.checkpoint_path.exists():
            # Legacy saves are real directories; move them aside for rollback.
            self.checkpoint_path.rename(self._backup_path)
        self._new_link.replace(self.checkpoint_path)
        self._link_published = True
        if self._live_alias is not None:
            self._live_alias.symlink_to('latest', target_is_directory=True)

    def rollback(self) -> None:
        """Restore the previous public path and discard the uncommitted version."""
        if self._live_alias is not None and self._live_alias.is_symlink():
            self._live_alias.unlink()
        if self._link_published:
            _remove_checkpoint_path(self.checkpoint_path)
        if self._backup_path.exists() or self._backup_path.is_symlink():
            self._backup_path.replace(self.checkpoint_path)
        shutil.rmtree(self._version_dir, ignore_errors=True)

    def cleanup_obsolete(self) -> None:
        """After commit, remove unreferenced weights and older ephemeral aliases."""
        previous = self._previous_version
        versions_dir = self._version_dir.parent.resolve()
        if previous is not None and previous.parent == versions_dir:
            still_referenced = any(path.is_symlink() and path.resolve() == previous
                                   for path in self._save_dir.iterdir())
            if not still_referenced:
                retire_version(previous)

        if self._live_alias is not None:
            current_version = self.checkpoint_path.resolve()
            for path in self._save_dir.iterdir():
                # Includes legacy timestamp aliases. Named saves point elsewhere.
                if path in (self._live_alias, self.checkpoint_path):
                    continue
                if path.is_symlink() and path.resolve() == current_version:
                    path.unlink()


class BaseCheckpointManager(BaseFileManager, ABC):
    """Checkpoint storage policy shared by Tinker and Twinkle.

    Subclasses implement only protocol-specific metadata and response construction.
    Backend calls, optimizer options and task scheduling remain in the handlers.
    """

    def __init__(self, token: str, training_run_manager: BaseTrainingRunManager):
        """
        Initialize the manager with a user token.

        Args:
            token: User's authentication token for directory isolation
            training_run_manager: Associated training run manager
        """
        self.token = token
        self.training_run_manager = training_run_manager

    @property
    @abstractmethod
    def path_prefix(self) -> str:
        """Return the path prefix (e.g., 'twinkle://')."""
        pass

    @abstractmethod
    def _create_checkpoint(self,
                           checkpoint_id: str,
                           checkpoint_type: str,
                           path: str,
                           size_bytes: int,
                           public: bool,
                           base_model: str | None = None,
                           is_lora: bool = False,
                           lora_rank: int | None = None,
                           train_unembed: bool | None = None,
                           train_mlp: bool | None = None,
                           train_attn: bool | None = None,
                           user_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Create checkpoint data.

        Args:
            checkpoint_id: The checkpoint identifier
            checkpoint_type: Type of checkpoint ('training' or 'sampler')
            path: The twinkle:// path to the checkpoint
            size_bytes: Size of the checkpoint in bytes
            public: Whether the checkpoint is public
            base_model: The base model name/path
            is_lora: Whether this is a LoRA checkpoint
            lora_rank: The LoRA rank if applicable
            train_unembed: Whether unembed layers are trained
            train_mlp: Whether MLP layers are trained
            train_attn: Whether attention layers are trained
            user_metadata: User-provided metadata

        Returns:
            Dictionary with checkpoint data
        """
        pass

    @abstractmethod
    def _parse_checkpoint(self, data: dict[str, Any]) -> Any:
        """
        Parse checkpoint data into the appropriate model.

        Args:
            data: Raw checkpoint data

        Returns:
            Checkpoint model instance
        """
        pass

    @abstractmethod
    def _create_checkpoints_response(self, checkpoints: list[Any]) -> Any:
        """
        Create a checkpoints list response.

        Args:
            checkpoints: List of checkpoints

        Returns:
            CheckpointsListResponse model instance
        """
        pass

    @abstractmethod
    def _create_parsed_path(self, path: str, training_run_id: str, checkpoint_type: str, checkpoint_id: str) -> Any:
        """
        Create a parsed path model.

        Returns:
            ParsedCheckpointPath model instance
        """
        pass

    @abstractmethod
    def _create_weights_info(self, run_info: dict[str, Any]) -> Any:
        """
        Create weights info from run info.

        Args:
            run_info: Training run info

        Returns:
            WeightsInfoResponse model instance
        """
        pass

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
        meta_path = self.get_ckpt_dir(model_id, checkpoint_id) / CHECKPOINT_INFO_FILENAME
        if not meta_path.exists():
            return None
        try:
            with open(meta_path) as f:
                return json.load(f)
        except Exception:
            return None

    def _write_ckpt_info(self, model_id: str, checkpoint_id: str, data: dict[str, Any]):
        """
        Write checkpoint metadata to disk.

        Args:
            model_id: The model identifier
            checkpoint_id: The checkpoint identifier
            data: Checkpoint metadata to write
        """
        ckpt_dir = self.get_ckpt_dir(model_id, checkpoint_id)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        meta_path = ckpt_dir / CHECKPOINT_INFO_FILENAME
        with open(meta_path, 'w') as f:
            json.dump(data, f, indent=2)

    def _build_checkpoint_metadata(self,
                                   model_id: str,
                                   name: str,
                                   checkpoint_path: Path,
                                   is_sampler: bool,
                                   public: bool = False) -> dict[str, Any]:
        if not validate_user_path(self.token, name):
            raise ValueError(f'Invalid checkpoint name: {name}')
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        checkpoint_type = 'sampler' if is_sampler else 'training'
        checkpoint_id = f'{weights_type}/{name}'
        path = f'{self.path_prefix}{model_id}/{checkpoint_id}'
        run_info = self.training_run_manager._read_info(model_id)
        return self._create_checkpoint(
            checkpoint_id=checkpoint_id,
            checkpoint_type=checkpoint_type,
            path=path,
            size_bytes=self.get_dir_size(checkpoint_path),
            public=public,
            base_model=run_info.get('base_model'),
            is_lora=run_info.get('is_lora', False),
            lora_rank=run_info.get('lora_rank'),
            train_unembed=run_info.get('train_unembed'),
            train_mlp=run_info.get('train_mlp'),
            train_attn=run_info.get('train_attn'),
            user_metadata=run_info.get('user_metadata'))

    def save(self, model_id: str, name: str, is_sampler: bool = False, public: bool = False) -> str:
        """Record metadata and the corresponding last-checkpoint pointer.

        This compatibility API does not write weights. Server handlers use
        ``save_training`` or ``save_sampler`` to coordinate backend writes.
        """
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        checkpoint_id = f'{weights_type}/{name}'
        ckpt_data = self._build_checkpoint_metadata(
            model_id=model_id,
            name=name,
            checkpoint_path=self.get_ckpt_dir(model_id, checkpoint_id),
            is_sampler=is_sampler,
            public=public)
        self._write_ckpt_info(model_id, checkpoint_id, ckpt_data)
        field = 'last_sampler_checkpoint' if is_sampler else 'last_checkpoint'
        self.training_run_manager.update(model_id, {field: ckpt_data})
        return f'{self.path_prefix}{model_id}/{checkpoint_id}'

    async def save_training(self, model_id: str, name: str | None,
                            save_weights: _CheckpointWeightSaver) -> tuple[str, str | None]:
        return await self._save_transaction(model_id, self.get_ckpt_name(name), save_weights, is_sampler=False)

    async def save_sampler(self, model_id: str, name: str | None,
                           save_weights: _CheckpointWeightSaver) -> tuple[str, str]:
        """Save weights, publish their link, then commit the run metadata.

        Named saves persist; unnamed saves replace ``latest`` and return a unique
        live URI. Return the public URI and checkpoint path. Resolving that URI
        yields a new physical path on overwrite, so backend caches see new weights.
        Both client dialects share the lock and the failure rollback below.
        """
        explicit_name = self.get_ckpt_name(name) if name else None
        if explicit_name == 'latest':
            raise RequestRejectedError('Checkpoint name "latest" is reserved for unnamed sampler saves.')
        return await self._save_transaction(model_id, explicit_name or 'latest', save_weights, is_sampler=True)

    async def _save_transaction(self, model_id: str, name: str, save_weights: _CheckpointWeightSaver,
                                *, is_sampler: bool) -> tuple[str, str | None]:
        version_id = uuid.uuid4().hex
        live_alias_name = f'live_{version_id}' if is_sampler and name == 'latest' else None
        uri_name = live_alias_name or name
        save_dir = Path(await asyncio.to_thread(self.get_save_dir, model_id, is_sampler=is_sampler))
        save_dir.mkdir(parents=True, exist_ok=True)
        async with _hold_checkpoint_lock(save_dir):
            staging = tempfile.TemporaryDirectory(prefix='.pending-', dir=save_dir, ignore_cleanup_errors=True)
            try:
                files = _CheckpointFiles(
                    save_dir=save_dir,
                    staging_dir=Path(staging.name),
                    name=name,
                    version_id=version_id,
                    live_alias_name=live_alias_name)
                perf = os.environ.get('TWINKLE_PERF') == '1'
                t0 = time.perf_counter() if perf else 0.0
                backend_path = await save_weights(name=name, output_dir=staging.name)
                if perf:
                    logger.info('[server][perf] weight-save total %.3fs model=%s ckpt=%s sampler=%s',
                                time.perf_counter() - t0, model_id, name, is_sampler)

                await _commit_in_thread(self._commit_checkpoint, files, model_id, uri_name, is_sampler)
            finally:
                await _commit_in_thread(staging.cleanup)
        directory = files.checkpoint_path.as_posix() if is_sampler or backend_path is not None else None
        weights_type = 'sampler_weights' if is_sampler else 'weights'
        return f'{self.path_prefix}{model_id}/{weights_type}/{uri_name}', directory

    def _commit_checkpoint(self, files: _CheckpointFiles, model_id: str, uri_name: str, is_sampler: bool) -> None:
        try:
            if not files.staged_checkpoint.is_dir():
                kind = 'sampler' if is_sampler else 'training'
                raise RuntimeError(f'Backend did not materialize the {kind} checkpoint.')
            metadata = self._build_checkpoint_metadata(
                model_id=model_id, name=uri_name, checkpoint_path=files.staged_checkpoint, is_sampler=is_sampler)
            files.publish(metadata)
            # Keep the backup until the run metadata commits.
            field = 'last_sampler_checkpoint' if is_sampler else 'last_checkpoint'
            self.training_run_manager.update(model_id, {field: metadata})
        except BaseException:
            files.rollback()
            raise
        try:
            files.cleanup_obsolete()
            reclaim_retired_versions(files.checkpoint_path.parent / '.versions')
        except OSError:
            logger.warning('Could not reclaim a superseded checkpoint after commit', exc_info=True)

    def get(self, model_id: str, checkpoint_id: str) -> Any | None:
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
        return self._parse_checkpoint(data)

    def list_checkpoints(self, model_id: str) -> Any | None:
        """List visible checkpoints sorted by creation time; absent runs return None.

        Hidden staging/version directories and aliases whose metadata identifies
        another public checkpoint are excluded.
        """
        run_dir = self.training_run_manager.get_model_dir(model_id)
        if not run_dir.exists():
            return None

        checkpoints = []
        # Iterate over weights and sampler_weights directories
        for weights_type in ['weights', 'sampler_weights']:
            type_dir = run_dir / weights_type
            if not type_dir.exists() or not type_dir.is_dir():
                continue
            for d in type_dir.iterdir():
                if not d.name.startswith('.') and d.is_dir() and (d / CHECKPOINT_INFO_FILENAME).exists():
                    checkpoint_id = f'{weights_type}/{d.name}'
                    ckpt = self.get(model_id, checkpoint_id)
                    if ckpt and ckpt.checkpoint_id == checkpoint_id:
                        checkpoints.append(ckpt)

        # Sort by creation time
        checkpoints.sort(key=lambda x: x.time)

        return self._create_checkpoints_response(checkpoints)

    def delete(self, model_id: str, checkpoint_id: str) -> bool:
        """Remove a checkpoint and refresh only its kind's last-checkpoint pointer.

        Checkpoint links own versions under .versions; legacy directories remain
        supported. Missing checkpoints, traversal attempts, and paths that are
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
        latest = ckpt_dir.with_name('latest') if ckpt_dir.parent.name == 'sampler_weights' else None
        if pending.is_symlink():
            self._remove_checkpoint_version(ckpt_dir, pending, latest)
            self._refresh_checkpoint_pointer(model_id, checkpoint_id)
            pending.unlink()
            return True

        # Delete only a checkpoint that the manager itself can resolve. This
        # rejects kind roots (``weights``), the run root (``.``), aliases whose
        # metadata names another checkpoint (``sampler_weights/latest``), and
        # any directory that has no checkpoint metadata.
        try:
            checkpoint = self.get(model_id, checkpoint_id)
        except ValueError:
            return False
        if checkpoint is None or checkpoint.checkpoint_id != checkpoint_id:
            return False

        if not ckpt_dir.exists():
            return False

        if ckpt_dir.is_symlink():
            target = ckpt_dir.resolve()
            if target.parent == (ckpt_dir.parent / '.versions').resolve():
                # Persist the version target before unlinking any public name.
                pending.symlink_to(target, target_is_directory=True)
                self._remove_checkpoint_version(ckpt_dir, pending, latest)
            else:
                ckpt_dir.unlink()
                if latest is not None and target == latest.resolve() and latest.exists():
                    _remove_checkpoint_path(latest)
        elif ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir)
        else:
            ckpt_dir.unlink()

        self._refresh_checkpoint_pointer(model_id, checkpoint_id)
        if pending.is_symlink():
            pending.unlink()
        return True

    def _remove_checkpoint_version(self, ckpt_dir: Path, pending: Path, latest: Path | None) -> None:
        target = ensure_inside(ckpt_dir.parent, pending.resolve())
        if target.parent != (ckpt_dir.parent / '.versions').resolve():
            raise ValueError('Invalid checkpoint version deletion target')
        # A newer checkpoint may have been published under the same name since a failed attempt.
        for link in (ckpt_dir, latest):
            if link is not None and link.is_symlink() and link.resolve() == target:
                link.unlink()
        retire_version(target)

    def _refresh_checkpoint_pointer(self, model_id: str, checkpoint_id: str) -> None:
        # Refresh only the pointer for the deleted checkpoint's kind.
        all_ckpts = self.list_checkpoints(model_id)
        kind = 'sampler' if checkpoint_id.startswith('sampler_weights/') else 'training'
        remaining = [ckpt for ckpt in all_ckpts.checkpoints if ckpt.checkpoint_type == kind] if all_ckpts else []
        last_ckpt = remaining[-1] if remaining else None
        field = 'last_sampler_checkpoint' if kind == 'sampler' else 'last_checkpoint'
        self.training_run_manager.update(model_id, {field: last_ckpt.model_dump(mode='json') if last_ckpt else None})

    def parse_path(self, path: str) -> Any | None:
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
        if len(parts) != 3:
            return None
        if parts[1] not in ['weights', 'sampler_weights']:
            return None
        checkpoint_type = 'training' if parts[1] == 'weights' else 'sampler'
        return self._create_parsed_path(
            path=path,
            training_run_id=parts[0],
            checkpoint_type=checkpoint_type,
            checkpoint_id='/'.join(parts[1:]),
        )

    def get_weights_info(self, checkpoint_path: str) -> Any | None:
        """Read local or Hub checkpoint metadata; unavailable weights return None."""
        try:
            resolved = self.resolve_load_path(checkpoint_path, validate_exists=False)
        except ValueError:
            return None

        if not resolved.is_twinkle_path:
            return self._get_weights_info_from_hub(checkpoint_path)

        ckpt_data = self._read_ckpt_info(resolved.training_run_id, resolved.checkpoint_id)
        if not ckpt_data or not ckpt_data.get('base_model'):
            return None
        return self._create_weights_info(ckpt_data)

    def _get_weights_info_from_hub(self, hub_model_id: str) -> Any | None:
        """
        Download and parse checkpoint_metadata.json from hub.

        Args:
            hub_model_id: The hub model ID (e.g., 'user/model-name')

        Returns:
            WeightsInfoResponse or None if not found or failed to download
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

            return self._create_weights_info(ckpt_data)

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
        Training URIs keep their public paths. External paths and the legacy fallback
        for nonstandard service URIs are preserved.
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
            return 'default', adapter_uri[len(self.path_prefix):]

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

    def resolve_load_path(self, path: str, validate_exists: bool = True) -> ResolvedLoadPath:
        """Resolve a service URI to the parent/name arguments expected by model.load.

        External paths and Hub IDs pass through as the name, with no parent directory.
        By default, require metadata in the caller's token-scoped run directory and
        an existing parent. ``validate_exists=False`` skips those existence checks.
        Malformed service URIs and unavailable checkpoints raise ValueError.
        """
        if not path.startswith(self.path_prefix):
            if is_remote_url(path):
                raise ValueError(
                    f'object-store checkpoint paths are not supported server-side: {path}. '
                    'The server stores checkpoints on local disk and hands out twinkle:// URIs; '
                    'load from oss:// / s3:// in a local/ray run instead.')
            return ResolvedLoadPath(
                checkpoint_name=path,
                checkpoint_dir=None,
                is_twinkle_path=False,
                training_run_id=None,
                checkpoint_id=None)

        parsed = self.parse_path(path)
        if not parsed:
            raise ValueError(f'Invalid {self.path_prefix} path format: {path}')

        training_run_id = parsed.training_run_id
        checkpoint_id = parsed.checkpoint_id
        checkpoint_name = checkpoint_id.split('/')[-1]
        if validate_exists:
            checkpoint = self.get(training_run_id, checkpoint_id)
            if not checkpoint:
                raise ValueError(f'Checkpoint not found or access denied: {path}')

        checkpoint_dir = self.get_ckpt_dir(training_run_id, checkpoint_id).parent
        if validate_exists and not checkpoint_dir.exists():
            raise ValueError(f'Checkpoint directory not found: {checkpoint_dir}')

        return ResolvedLoadPath(
            checkpoint_name=checkpoint_name,
            checkpoint_dir=checkpoint_dir.as_posix(),
            is_twinkle_path=True,
            training_run_id=training_run_id,
            checkpoint_id=checkpoint_id)

    def resolve_checkpoint_dir(self, path: str) -> str:
        """Resolve a full directory for resume/upload; preserve external paths.

        ``resolve_load_path`` supplies parent/name arguments to model.load.
        Resume and upload instead consume the full checkpoint directory.
        Sampler caching uses ``parse_adapter_uri`` to resolve version symlinks.
        """
        resolved = self.resolve_load_path(path)
        if resolved.checkpoint_dir is None:
            return path
        return (Path(resolved.checkpoint_dir) / resolved.checkpoint_name).as_posix()

    def resolve_upload_dir(self, path: str) -> str:
        """Resolve an owned checkpoint or a local path inside the caller's save directory."""
        if path.startswith(self.path_prefix):
            return self.resolve_checkpoint_dir(path)
        return str(ensure_inside(self.training_run_manager.get_base_dir(), Path(path)))

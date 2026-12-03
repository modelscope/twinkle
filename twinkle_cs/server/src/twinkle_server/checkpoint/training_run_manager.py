# Copyright (c) ModelScope Contributors. All rights reserved.
"""Base file manager and abstract training-run manager.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from twinkle import get_logger
from twinkle.protocol.types.training import Cursor, TrainingRun, TrainingRunsResponse
from twinkle.utils.parallel import FileLock, acquire_lock, release_lock
from .paths import (SAVE_DIR_POINTER_KEY, TRAIN_RUN_INFO_FILENAME, TWINKLE_DEFAULT_SAVE_DIR, _hash_token,
                    _resolve_client_save_dir, ensure_inside, validate_ownership)

logger = get_logger()


class TrainingRunManager:
    """Read and write token-scoped run metadata."""

    train_run_info_filename = TRAIN_RUN_INFO_FILENAME

    def __init__(self, token: str):
        """
        Initialize the manager with a user token.

        Args:
            token: User's authentication token for directory isolation
        """
        self.token = token

    def _token_base_dir(self, save_dir: str | None = None) -> Path:
        if save_dir:
            base_path = _resolve_client_save_dir(save_dir)
        else:
            base_path = Path(TWINKLE_DEFAULT_SAVE_DIR).absolute()
        return base_path / _hash_token(self.token)

    def _default_model_dir(self, model_id: str) -> Path:
        return self._token_base_dir() / model_id

    def _read_json_file(self, path: Path) -> dict[str, Any]:
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}

    def _read_save_dir_pointer(self, model_id: str) -> dict[str, Any] | None:
        data = self._read_json_file(self._default_model_dir(model_id) / self.train_run_info_filename)
        if data.get(SAVE_DIR_POINTER_KEY):
            return data
        return None

    @staticmethod
    def _extract_save_dir(run_config: Any) -> str | None:
        save_dir = getattr(run_config, 'save_dir', None)
        if save_dir:
            return save_dir
        model_extra = getattr(run_config, 'model_extra', None)
        if isinstance(model_extra, dict):
            save_dir = model_extra.get('save_dir')
            if save_dir:
                return save_dir
        user_metadata = getattr(run_config, 'user_metadata', None)
        if isinstance(user_metadata, dict):
            return user_metadata.get('save_dir')
        return None

    def get_base_dir(self) -> Path:
        """
        Get base directory with token-based isolation.

        The token is never written to disk in plaintext; instead a salted
        HMAC-SHA256 digest is used as the directory name so that the real
        token cannot be recovered by inspecting the filesystem.

        Returns:
            Path to token-specific base directory
        """
        return self._token_base_dir()

    def get_model_dir(self, model_id: str, save_dir: str | None = None) -> Path:
        """
        Get model directory with token-based isolation.

        Args:
            model_id: The model identifier

        Returns:
            Path to model directory
        """
        if save_dir:
            base = self._token_base_dir(save_dir)
            return ensure_inside(base, base / model_id)

        pointer = self._read_save_dir_pointer(model_id)
        if pointer and pointer.get('save_dir'):
            base = self._token_base_dir(pointer.get('save_dir'))
            return ensure_inside(base, base / model_id)
        base = self.get_base_dir()
        return ensure_inside(base, base / model_id)

    def _read_info(self, model_id: str) -> dict[str, Any]:
        """
        Read training run metadata from disk.

        Args:
            model_id: The model identifier

        Returns:
            Dictionary with metadata or empty dict if not found
        """
        return self._read_json_file(self.get_model_dir(model_id) / self.train_run_info_filename)

    def _write_info(self, model_id: str, data: dict[str, Any]):
        """
        Write training run metadata to disk.

        Args:
            model_id: The model identifier
            data: Metadata to write
        """
        save_dir = data.get('save_dir')
        model_dir = self.get_model_dir(model_id, save_dir=save_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = model_dir / self.train_run_info_filename
        self._write_json_atomic(metadata_path, data)
        if save_dir:
            pointer_dir = self._default_model_dir(model_id)
            if pointer_dir.resolve() != model_dir.resolve():
                pointer_dir.mkdir(parents=True, exist_ok=True)
                pointer_path = pointer_dir / self.train_run_info_filename
                pointer_data = {
                    SAVE_DIR_POINTER_KEY: True,
                    'training_run_id': model_id,
                    'save_dir': save_dir,
                }
                self._write_json_atomic(pointer_path, pointer_data)

    @staticmethod
    def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
        """Replace a complete JSON file, leaving the previous file on failure."""
        pending: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode='w', dir=path.parent, prefix=f'.{path.name}-', delete=False) as stream:
                pending = Path(stream.name)
                json.dump(data, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    def save(self, model_id: str, run_config: Any):
        """
        Save training run metadata with token-based isolation.

        Args:
            model_id: Unique identifier for the model
            run_config: Configuration for the training run
        """
        lora = run_config.lora_config
        new_data = TrainingRun(
            training_run_id=model_id,
            model_owner=self.token,
            base_model=run_config.base_model,
            user_metadata=run_config.user_metadata,
            is_lora=lora is not None,
            lora_rank=lora.rank if lora else None,
            last_request_time=datetime.now(),
        ).model_dump(mode='json')
        if lora:
            new_data.update(train_unembed=lora.train_unembed, train_mlp=lora.train_mlp, train_attn=lora.train_attn)
        save_dir = self._extract_save_dir(run_config)
        if save_dir:
            new_data['save_dir'] = _resolve_client_save_dir(save_dir).as_posix()
        self._write_info(model_id, new_data)

    def get(self, model_id: str) -> TrainingRun | None:
        """
        Get training run metadata.

        Args:
            model_id: The model identifier

        Returns:
            TrainingRun object or None if not found
        """
        data = self._read_info(model_id)
        if not data:
            return None
        return TrainingRun.model_validate(data)

    def get_with_permission(self, model_id: str) -> TrainingRun | None:
        run = self.get(model_id)
        return run if run and validate_ownership(self.token, run.model_owner) else None

    def set_last_checkpoint(self, model_id: str, checkpoint: dict | None, *, is_sampler: bool) -> None:
        """Commit one checkpoint pointer without rewriting the run's storage location."""
        model_dir = self.get_model_dir(model_id)
        lock = FileLock(str(model_dir / '.run.lock'))
        acquire_lock(lock, blocking=True)
        try:
            path = model_dir / self.train_run_info_filename
            info = self._read_json_file(path)
            if info:
                field = 'last_sampler_checkpoint' if is_sampler else 'last_checkpoint'
                info[field] = checkpoint
                self._write_json_atomic(path, info)
        finally:
            release_lock(lock)

    def list_runs(self, limit: int = 20, offset: int = 0) -> TrainingRunsResponse:
        """
        List training runs for the current user.

        Args:
            limit: Maximum number of results
            offset: Offset for pagination

        Returns:
            TrainingRunsResponse with list of training runs
        """
        base_dir = self.get_base_dir()
        candidates = []
        if base_dir.exists():
            for d in base_dir.iterdir():
                if d.is_dir() and (d / self.train_run_info_filename).exists():
                    candidates.append(d)

        candidates.sort(key=lambda d: (d / self.train_run_info_filename).stat().st_mtime, reverse=True)

        # All runs in the token directory belong to this user
        runs = []
        for d in candidates:
            run = self.get(d.name)
            if run:
                runs.append(run)

        total = len(runs)
        selected = runs[offset:offset + limit]

        return TrainingRunsResponse(
            training_runs=selected, cursor=Cursor(limit=limit, offset=offset, total_count=total))

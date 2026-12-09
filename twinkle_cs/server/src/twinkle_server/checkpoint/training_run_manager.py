# Copyright (c) ModelScope Contributors. All rights reserved.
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
                    _resolve_client_save_dir, _token_fingerprint, ensure_inside, validate_ownership)

logger = get_logger()


class TrainingRunManager:
    """Read and write token-scoped run metadata."""

    def __init__(self, token: str):
        """Bind the user token used for directory isolation."""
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
        data = self._read_json_file(self._default_model_dir(model_id) / TRAIN_RUN_INFO_FILENAME)
        if data.get(SAVE_DIR_POINTER_KEY):
            return data
        return None

    def get_base_dir(self) -> Path:
        """Token-isolated base directory, named by a salted HMAC-SHA256 digest
        so the raw token is never written to disk."""
        return self._token_base_dir()

    def get_model_dir(self, model_id: str, save_dir: str | None = None) -> Path:
        """Token-isolated model directory."""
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
        """Read run metadata from disk, or an empty dict if not found."""
        return self._read_json_file(self.get_model_dir(model_id) / TRAIN_RUN_INFO_FILENAME)

    def _write_info(self, model_id: str, data: dict[str, Any]):
        """Write run metadata to disk."""
        save_dir = data.get('save_dir')
        model_dir = self.get_model_dir(model_id, save_dir=save_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = model_dir / TRAIN_RUN_INFO_FILENAME
        self._write_json_atomic(metadata_path, data)
        if save_dir:
            pointer_dir = self._default_model_dir(model_id)
            if pointer_dir.resolve() != model_dir.resolve():
                pointer_dir.mkdir(parents=True, exist_ok=True)
                pointer_path = pointer_dir / TRAIN_RUN_INFO_FILENAME
                pointer_data = {
                    SAVE_DIR_POINTER_KEY: True,
                    'training_run_id': model_id,
                    'save_dir': save_dir,
                }
                self._write_json_atomic(pointer_path, pointer_data)

    @staticmethod
    def _write_json_atomic(path: Path, data: dict[str, Any], *, preserve_mtime: bool = False) -> None:
        """Replace a complete JSON file, leaving the previous file on failure."""
        pending: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode='w', dir=path.parent, prefix=f'.{path.name}-', delete=False) as stream:
                pending = Path(stream.name)
                json.dump(data, stream, indent=2)
                stream.flush()
                if preserve_mtime:
                    previous = path.stat()
                    os.utime(stream.fileno(), ns=(previous.st_atime_ns, previous.st_mtime_ns))
                os.fsync(stream.fileno())
            os.replace(pending, path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    def save(self, model_id: str, run_config: Any):
        """Save training-run metadata for model_id from run_config."""
        lora = run_config.lora_config
        new_data = TrainingRun(
            training_run_id=model_id,
            model_owner=_token_fingerprint(self.token),
            base_model=run_config.base_model,
            user_metadata=run_config.user_metadata,
            is_lora=lora is not None,
            lora_rank=lora.rank if lora else None,
            last_request_time=datetime.now(),
        ).model_dump(mode='json')
        if lora:
            new_data.update(train_unembed=lora.train_unembed, train_mlp=lora.train_mlp, train_attn=lora.train_attn)
        save_dir = getattr(run_config, 'save_dir', None)
        if save_dir:
            new_data['save_dir'] = _resolve_client_save_dir(save_dir).as_posix()
        self._write_info(model_id, new_data)

    def get(self, model_id: str) -> TrainingRun | None:
        """Get training-run metadata, or None if not found."""
        data = self._read_info(model_id)
        if not data:
            return None
        return TrainingRun.model_validate(data)

    def get_with_permission(self, model_id: str) -> TrainingRun | None:
        run = self.get(model_id)
        if not run or not validate_ownership(self.token, run.model_owner):
            return None
        owner_fingerprint = _token_fingerprint(self.token)
        if run.model_owner == owner_fingerprint:
            return run
        model_dir = self.get_model_dir(model_id)
        lock = FileLock(str(model_dir / '.run.lock'))
        acquire_lock(lock, blocking=True)
        try:
            data = self._read_info(model_id)
            if not data or not validate_ownership(self.token, data.get('model_owner', '')):
                return None
            if data['model_owner'] == owner_fingerprint:
                return TrainingRun.model_validate(data)
            data['model_owner'] = owner_fingerprint
            # The list endpoint orders runs by mtime. Changing the owner format is not a run update.
            self._write_json_atomic(model_dir / TRAIN_RUN_INFO_FILENAME, data, preserve_mtime=True)
            return TrainingRun.model_validate(data)
        finally:
            release_lock(lock)

    def set_last_checkpoint(self, model_id: str, checkpoint: dict | None, *, is_sampler: bool) -> None:
        """Commit one checkpoint pointer without rewriting the run's storage location."""
        model_dir = self.get_model_dir(model_id)
        lock = FileLock(str(model_dir / '.run.lock'))
        acquire_lock(lock, blocking=True)
        try:
            path = model_dir / TRAIN_RUN_INFO_FILENAME
            info = self._read_json_file(path)
            if info:
                field = 'last_sampler_checkpoint' if is_sampler else 'last_checkpoint'
                info[field] = checkpoint
                self._write_json_atomic(path, info)
        finally:
            release_lock(lock)

    def update_user_metadata(self, model_id: str, metadata: dict[str, Any]) -> None:
        """Merge metadata into the run's record without rewriting its storage location."""
        model_dir = self.get_model_dir(model_id)
        lock = FileLock(str(model_dir / '.run.lock'))
        acquire_lock(lock, blocking=True)
        try:
            path = model_dir / TRAIN_RUN_INFO_FILENAME
            info = self._read_json_file(path)
            if info:
                info['user_metadata'] = {**(info.get('user_metadata') or {}), **metadata}
                self._write_json_atomic(path, info)
        finally:
            release_lock(lock)

    def list_runs(self, limit: int = 20, offset: int = 0) -> TrainingRunsResponse:
        """List the current user's training runs with limit/offset pagination."""
        base_dir = self.get_base_dir()
        candidates = []
        if base_dir.exists():
            for d in base_dir.iterdir():
                if d.is_dir() and (d / TRAIN_RUN_INFO_FILENAME).exists():
                    candidates.append(d)

        candidates.sort(key=lambda d: (d / TRAIN_RUN_INFO_FILENAME).stat().st_mtime, reverse=True)

        # All runs in the token directory belong to this user
        runs = []
        for d in candidates:
            run = self.get_with_permission(d.name)
            if run:
                runs.append(run)

        total = len(runs)
        selected = runs[offset:offset + limit]

        return TrainingRunsResponse(
            training_runs=selected, cursor=Cursor(limit=limit, offset=offset, total_count=total))

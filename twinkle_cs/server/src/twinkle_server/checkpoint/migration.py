# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import json
from pydantic import ValidationError

from twinkle.protocol.types.training import Checkpoint
from twinkle.utils.parallel import FileLock
from .paths import (
    CHECKPOINT_INFO_FILENAME,
    MODEL_OWNER_HMAC,
    MODEL_OWNER_SCHEME,
    SAVE_DIR_POINTER_KEY,
    TRAIN_RUN_INFO_FILENAME,
    _token_fingerprint,
)
from .training_run_manager import TrainingRunManager

_PENDING_PREFIX = ".migrating-"
_KINDS = {"weights": "training", "sampler_weights": "sampler"}


def _read_record(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular metadata file at {path}")
    try:
        record = json.loads(path.read_text())
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError(f"Invalid JSON in {path}") from None
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _runs(roots: list[Path]) -> dict[Path, dict]:
    runs = {}
    pointers = {}
    for root in roots:
        for owner in root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{16}", owner.name):
                continue
            if owner.is_symlink() or not owner.is_dir():
                raise ValueError(f"Expected a regular owner directory at {owner}")
            for run in owner.iterdir():
                if run.name.startswith(".") or not run.is_dir():
                    continue
                if run.is_symlink():
                    raise ValueError(f"Expected a regular run directory at {run}")
                info = run / TRAIN_RUN_INFO_FILENAME
                if not info.exists() and not info.is_symlink():
                    continue
                data = _read_record(info)
                if data.get("training_run_id") != run.name:
                    raise ValueError(f"Run ID does not match {info}")
                if data.get(SAVE_DIR_POINTER_KEY):
                    save_dir = data.get("save_dir")
                    if not isinstance(save_dir, str) or not Path(save_dir).is_absolute():
                        raise ValueError(f"Invalid save_dir pointer in {info}")
                    pointers[info] = Path(save_dir).resolve() / owner.name / run.name
                else:
                    runs[run] = data
    for info, target in pointers.items():
        if target.parent.parent not in roots:
            raise ValueError(f"Include --save-root {target.parent.parent} for the pointer in {info}")
        if target not in runs:
            raise ValueError(f"Missing run metadata for the pointer in {info}")
    return runs


def _normalize_run_record(record: dict, run_id: str, source: Path) -> dict:
    normalized = record.copy()
    owner = record.get("model_owner")
    scheme = record.get(MODEL_OWNER_SCHEME)
    if not isinstance(owner, str):
        raise ValueError(f"Expected a run owner in {source}")
    if scheme is None:
        fingerprint = _token_fingerprint(owner)
    elif scheme == MODEL_OWNER_HMAC and re.fullmatch(r"[0-9a-f]{64}", owner):
        fingerprint = owner
    else:
        raise ValueError(f"Invalid run owner format in {source}")
    if fingerprint[:16] != source.parent.parent.name:
        raise ValueError(f"Run owner or TWINKLE_TOKEN_SALT does not match {source}")
    normalized["model_owner"] = fingerprint
    normalized[MODEL_OWNER_SCHEME] = MODEL_OWNER_HMAC
    for field, kind in (("last_checkpoint", "weights"), ("last_sampler_checkpoint", "sampler_weights")):
        if record.get(field) is not None:
            normalized[field] = _normalize(record[field], run_id, kind, source)
    return normalized


def _normalize(record: dict, run_id: str, kind: str, source: Path) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"Expected checkpoint metadata in {source}")
    checkpoint_id = record.get("checkpoint_id")
    if not isinstance(checkpoint_id, str):
        raise ValueError(f"Missing checkpoint ID in {source}")
    folder, _, name = checkpoint_id.partition("/")
    expected = f"twinkle://{run_id}/{checkpoint_id}"
    path = record.get("twinkle_path") or record.get("tinker_path") or record.get("path") or expected
    if (
        folder != kind
        or not name
        or name.startswith(".")
        or "/" in name
        or ".." in name
        or record.get("checkpoint_type") != _KINDS[kind]
        or path != expected
    ):
        raise ValueError(f"Checkpoint ID, type or URI does not match its run in {source}")
    normalized = {key: value for key, value in record.items() if key not in ("tinker_path", "path")}
    normalized["twinkle_path"] = path
    try:
        Checkpoint.model_validate(normalized)
    except ValidationError:
        raise ValueError(f"Invalid checkpoint metadata in {source}") from None
    return normalized


def _physical_path(public: Path, marker: Path, versions: Path) -> Path:
    if marker.is_symlink():
        link = marker.readlink()
        if len(link.parts) != 2 or link.parts[0] != versions.name or not re.fullmatch(r"[0-9a-f]{32}", link.name):
            raise ValueError(f"Invalid migration marker at {marker}")
        destination = marker.parent / link
        if public.is_symlink() or destination.is_symlink() or public.exists() == destination.exists():
            raise ValueError(f"Conflicting checkpoint migration state at {marker}")
        return public if public.exists() else destination
    if marker.exists():
        raise ValueError(f"Expected a migration symlink at {marker}")
    if public.is_symlink():
        target = public.resolve(strict=True)
        if target.parent != versions:
            raise ValueError(f"Checkpoint link points outside its version directory at {public}")
        return target
    return public


def _plan_kind(directory: Path, run_id: str, moves: list[Path], updates: dict[Path, dict],
               legacy_live: dict[Path, Path]) -> None:
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"Expected a regular checkpoint directory at {directory}")
    if not directory.exists():
        return
    versions = directory / ".versions"
    if versions.is_symlink() or (versions.exists() and not versions.is_dir()):
        raise ValueError(f"Expected a regular version directory at {versions}")
    entries = {
        path.name.removeprefix(_PENDING_PREFIX)
        for path in directory.iterdir()
        if not path.name.startswith(".") or path.name.startswith(_PENDING_PREFIX)
    }
    for name in sorted(entries):
        if not name or name.startswith("."):
            raise ValueError(f"Invalid migration marker in {directory}")
        public = directory / name
        marker = directory / f"{_PENDING_PREFIX}{name}"
        if (
            directory.name == "sampler_weights"
            and name.startswith("live_")
            and public.is_symlink()
            and public.readlink() == Path("latest")
            and not (marker.exists() or marker.is_symlink())
        ):
            if "latest" not in entries:
                raise ValueError(f"Missing latest checkpoint for {public}")
            continue
        physical = _physical_path(public, marker, versions)
        info = physical / CHECKPOINT_INFO_FILENAME
        if not info.exists() and not info.is_symlink():
            if public.is_symlink() or marker.is_symlink():
                raise ValueError(f"Missing checkpoint metadata for {public}")
            continue
        data = _read_record(info)
        normalized = _normalize(data, run_id, directory.name, info)
        checkpoint_id = normalized["checkpoint_id"]
        if checkpoint_id != f"{directory.name}/{name}":
            alias = directory / checkpoint_id.partition("/")[2]
            if (
                directory.name != "sampler_weights"
                or name != "latest"
                or not alias.name.startswith("live_")
                or not alias.is_symlink()
                or (alias.readlink() != Path("latest") and alias.resolve() != physical)
            ):
                raise ValueError(f"Checkpoint ID does not match {public}")
            legacy_live[public] = alias
            normalized["ephemeral"] = True
        if normalized != data:
            updates[info] = normalized
        if not public.is_symlink():
            for entry in physical.rglob("*"):
                if entry.is_symlink() and (
                    entry.readlink().is_absolute() or not entry.resolve(strict=True).is_relative_to(physical)
                ):
                    raise ValueError(f"Checkpoint contains a link that cannot be moved at {entry}")
            moves.append(public)


def _publish_directory(public: Path) -> None:
    marker = public.with_name(f"{_PENDING_PREFIX}{public.name}")
    if not marker.is_symlink():
        versions = public.parent / ".versions"
        versions.mkdir(exist_ok=True)
        marker.symlink_to(Path(versions.name) / uuid4().hex, target_is_directory=True)
    # The marker is the new public link. It survives an interruption between
    # moving the directory out of the way and replacing the public name.
    if public.exists():
        public.rename(marker.resolve())
    marker.replace(public)


def _publish_live_alias(latest: Path, alias: Path) -> None:
    target = latest.resolve(strict=True).relative_to(latest.parent)
    pending = alias.with_name(f".direct-{alias.name}")
    if not pending.is_symlink():
        pending.symlink_to(target, target_is_directory=True)
    if pending.readlink() != target:
        raise ValueError(f"Invalid sampler migration marker at {pending}")
    pending.replace(alias)
    # Only the alias in the metadata identifies this version. The others have
    # already expired, even if a previous retirement failed to unlink them.
    for previous in latest.parent.glob("live_*"):
        if previous.is_symlink() and previous.readlink() == Path("latest"):
            previous.unlink()
    latest.unlink()


def migrate_checkpoints(save_roots: list[Path], *, apply: bool = False) -> tuple[int, int, int]:
    """Validate all roots, then convert metadata and move directories in place."""
    roots = sorted({path.expanduser().resolve(strict=True) for path in save_roots})
    with ExitStack() as locks:
        for root in roots:
            if not root.is_dir():
                raise ValueError(f"Expected a save root directory at {root}")
            if apply:
                locks.enter_context(FileLock(str(root / ".checkpoint-migration.lock"), timeout=0))
        moves: list[Path] = []
        updates: dict[Path, dict] = {}
        legacy_live: dict[Path, Path] = {}
        for run, data in _runs(roots).items():
            for kind in _KINDS:
                _plan_kind(run / kind, run.name, moves, updates, legacy_live)
            info = run / TRAIN_RUN_INFO_FILENAME
            normalized = _normalize_run_record(data, run.name, info)
            if normalized != data:
                updates[info] = normalized
        if apply:
            for path, data in updates.items():
                if path.name == TRAIN_RUN_INFO_FILENAME:
                    with FileLock(str(path.parent / '.run.lock')):
                        current = _read_record(path)
                        normalized = _normalize_run_record(current, path.parent.name, path)
                        if normalized != current:
                            TrainingRunManager._write_json_atomic(path, normalized, preserve_mtime=True)
                else:
                    TrainingRunManager._write_json_atomic(path, data)
            for public in moves:
                _publish_directory(public)
            for latest, alias in legacy_live.items():
                _publish_live_alias(latest, alias)
        return len(moves), len(updates), len(legacy_live)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Path constants, token hashing, client-save-dir resolution, and permission
helpers for the checkpoint subsystem.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from twinkle_server.identity import CHECKPOINT_SALT_DEFAULT, fingerprint

TWINKLE_DEFAULT_SAVE_DIR = os.environ.get('TWINKLE_DEFAULT_SAVE_DIR', './outputs')
CHECKPOINT_INFO_FILENAME = 'checkpoint_metadata.json'
TRAIN_RUN_INFO_FILENAME = 'twinkle_metadata.json'
SAVE_DIR_POINTER_KEY = 'save_dir_pointer'

# Salt used when hashing tokens for directory isolation.
# Override via env var TWINKLE_TOKEN_SALT to customise per-deployment.
_TOKEN_SALT = os.environ.get('TWINKLE_TOKEN_SALT', CHECKPOINT_SALT_DEFAULT)


def normalize_checkpoint_metadata(data: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Read checkpoint paths written by older servers in the shared storage format."""
    if 'twinkle_path' in data:
        return data
    fields = data.copy()
    path = fields.pop('tinker_path', None) or fields.pop('path', None)
    if path is None and fields.get('checkpoint_id'):
        path = f"twinkle://{model_id}/{fields['checkpoint_id']}"
    if path is not None:
        fields['twinkle_path'] = path
    return fields


def _hash_token(token: str) -> str:
    """Return a salted HMAC-SHA256 hex digest of *token*.

    The digest is used as the per-user base directory name so that the raw
    token value is never written to the filesystem.
    """
    return fingerprint(token, _TOKEN_SALT)[:16]


def _resolve_client_save_dir(save_dir: str) -> Path:
    if not save_dir:
        raise ValueError(f'Invalid save_dir: {save_dir}')
    path = Path(save_dir).expanduser().resolve()
    if not path.exists():
        raise ValueError(f'save_dir does not exist on the server: {path.as_posix()}')
    if not path.is_dir():
        raise ValueError(f'save_dir is not a directory on the server: {path.as_posix()}')
    return path


def validate_user_path(token: str, path: str) -> bool:
    """
    Validate that the path is safe and belongs to the user.

    This function checks:
    1. Path doesn't contain '..' (directory traversal attack prevention)
    2. Path doesn't start with '/' (absolute path prevention)
    3. Path doesn't contain null bytes
    4. Path components are reasonable

    Args:
        token: User's authentication token (used to identify ownership)
        path: The path to validate

    Returns:
        True if path is safe, False otherwise
    """
    if not path:
        return False

    # Check for directory traversal attempts
    if '..' in path:
        return False

    # Check for null bytes (security vulnerability)
    if '\x00' in path:
        return False

    # Check for suspicious patterns
    suspicious_patterns = [
        r'\.\./',  # Directory traversal
        r'/\.\.',
        r'^/',  # Absolute path
        r'^\.\.',  # Starts with ..
        r'~',  # Home directory expansion
    ]
    for pattern in suspicious_patterns:
        if re.search(pattern, path):
            return False

    return True


def ensure_inside(base: Path, candidate: Path) -> Path:
    """Refuse a path that escapes ``base`` after resolution; return ``candidate`` unchanged.

    The string-level checks in :func:`validate_user_path` miss two escape routes: the
    ``Path('/a') / '/b'`` absolute-reset semantics (a leading slash silently replaces the whole
    prefix) and symlinks pointing outside the base. Containment is therefore verified on the
    resolved paths here, at the single places where user-controlled ids become directory
    segments (``get_model_dir`` / ``get_ckpt_dir``). The unresolved candidate is returned so
    callers that inspect ``is_symlink()`` keep working; a symlink escaping ``base`` is rejected.
    """
    resolved_base = base.resolve()
    resolved = candidate.resolve()
    if resolved == resolved_base or not resolved.is_relative_to(resolved_base):
        raise ValueError(f'Path escapes the permitted directory: {candidate}')
    return candidate


def validate_ownership(token: str, model_owner: str) -> bool:
    """
    Validate that the user owns the resource.

    Args:
        token: User's authentication token
        model_owner: The owner of the model/checkpoint

    Returns:
        True if user owns the resource, False otherwise
    """
    if not token or not model_owner:
        return False
    return token == model_owner

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import hmac
import os
import re
from pathlib import Path

from twinkle_server.identity import CHECKPOINT_SALT_DEFAULT, fingerprint

TWINKLE_DEFAULT_SAVE_DIR = os.environ.get('TWINKLE_DEFAULT_SAVE_DIR', './outputs')
CHECKPOINT_INFO_FILENAME = 'checkpoint_metadata.json'
TRAIN_RUN_INFO_FILENAME = 'twinkle_metadata.json'
SAVE_DIR_POINTER_KEY = 'save_dir_pointer'
MODEL_OWNER_SCHEME = 'model_owner_scheme'
MODEL_OWNER_HMAC = 'hmac-sha256'

# Salt used when hashing tokens for directory isolation.
# Override via env var TWINKLE_TOKEN_SALT to customise per-deployment.
_TOKEN_SALT = os.environ.get('TWINKLE_TOKEN_SALT', CHECKPOINT_SALT_DEFAULT)


def _token_fingerprint(token: str) -> str:
    return fingerprint(token, _TOKEN_SALT)


def _hash_token(token: str) -> str:
    """Return a salted HMAC-SHA256 digest of *token* as the per-user directory
    name, so the raw token is never written to the filesystem."""
    return _token_fingerprint(token)[:16]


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
    """True if the path is safe: rejects '..', leading '/', '~' and null bytes."""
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

    String-level checks miss ``Path('/a') / '/b'`` absolute-reset semantics and
    symlinks, so containment is verified on resolved paths. The unresolved
    candidate is returned so callers inspecting ``is_symlink()`` keep working.
    """
    resolved_base = base.resolve()
    resolved = candidate.resolve()
    if resolved == resolved_base or not resolved.is_relative_to(resolved_base):
        raise ValueError(f'Path escapes the permitted directory: {candidate}')
    return candidate


def validate_ownership(token: str, model_owner: str, scheme: str | None = None) -> bool:
    """True if the token matches the resource owner."""
    if not token or not isinstance(model_owner, str) or not model_owner:
        return False
    if scheme is None:
        expected = token
    elif scheme == MODEL_OWNER_HMAC:
        expected = _token_fingerprint(token)
    else:
        return False
    return hmac.compare_digest(expected.encode(), model_owner.encode())

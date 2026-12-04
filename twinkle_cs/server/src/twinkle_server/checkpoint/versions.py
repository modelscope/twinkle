# Copyright (c) ModelScope Contributors. All rights reserved.
"""Keep managed checkpoint versions available while consumers hold a version."""

import shutil
from pathlib import Path
from uuid import uuid4

from twinkle.utils.parallel import FileLock, acquire_lock, release_lock


def _guard(versions):
    return FileLock(str(versions / ".reclaim.lock"))


def _retired(version):
    return version.parent / f".{version.name}.retired"


def _reclaim(version):
    marker = _retired(version)
    if not marker.exists():
        return
    for path in version.parent.glob(f".{version.name}.*.pin"):
        pin = FileLock(str(path))
        if not acquire_lock(pin, blocking=False):
            return
        release_lock(pin)
        path.unlink(missing_ok=True)
    if version.is_dir():
        shutil.rmtree(version)
    marker.unlink(missing_ok=True)


def retire_version(version):
    """Retire a version after publication no longer references it."""
    with _guard(version.parent):
        if version.is_dir():
            _retired(version).touch()
        _reclaim(version)


def reclaim_retired_versions(versions):
    """Reap versions whose replay owner exited without releasing its pin."""
    with _guard(versions):
        for marker in versions.glob(".*.retired"):
            _reclaim(versions / marker.name[1 : -len(".retired")])


class CheckpointPin:
    """A process-owned version pin. File locks are released by the OS if the owner exits."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._pin = None
        self._pin_path = None

    def acquire(self):
        # The caller holds the live checkpoint read lock until this pin is installed.
        if self.path.parent.name != ".versions":
            raise ValueError("Expected a managed checkpoint version")
        with _guard(self.path.parent):
            if not self.path.is_dir():
                raise FileNotFoundError(self.path)
            self._pin_path = self.path.parent / f".{self.path.name}.{uuid4().hex}.pin"
            self._pin = FileLock(str(self._pin_path), thread_local=False)
            acquire_lock(self._pin, blocking=True)

    def close(self):
        if self._pin is None:
            return
        with _guard(self.path.parent):
            release_lock(self._pin)
            self._pin_path.unlink(missing_ok=True)
            self._pin = None
            _reclaim(self.path)

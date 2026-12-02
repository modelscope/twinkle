# Copyright (c) ModelScope Contributors. All rights reserved.
"""Keep managed checkpoint versions available while a sampler can replay them."""

import os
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
    for path in (version / ".replay").glob("*.lock"):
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


class ReplayCheckpoint:
    """A process-owned pin. File locks are released by the OS if the owner exits."""

    def __init__(self, path: str):
        self.source = Path(path)
        self.path = self.source
        self._pin = None
        self._pin_path = None

    def acquire(self):
        # The caller holds the live checkpoint read lock until this pin is installed.
        legacy = self.source.parent.name != ".versions"
        versions = self.source.parent / ".versions" if legacy else self.source.parent
        versions.mkdir(exist_ok=True)
        with _guard(versions):
            if legacy:
                self.path = versions / uuid4().hex
                # Legacy saves are mutable directories. A hard-linked snapshot keeps
                # their files without duplicating the weights on shared storage.
                try:
                    shutil.copytree(self.source, self.path, copy_function=os.link)
                    _retired(self.path).touch()
                except BaseException:
                    shutil.rmtree(self.path, ignore_errors=True)
                    raise
            pins = self.path / ".replay"
            pins.mkdir(exist_ok=True)
            self._pin_path = pins / f"{uuid4().hex}.lock"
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

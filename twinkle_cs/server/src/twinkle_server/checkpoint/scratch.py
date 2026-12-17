# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
import shutil
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from filelock import FileLock
from pathlib import Path
from twinkle_server.config.env_propagation import (CHECKPOINT_SCRATCH_DIR_ENV,
                                                   CHECKPOINT_SCRATCH_SAVE_RESERVE_DEFAULT_GB,
                                                   CHECKPOINT_SCRATCH_SAVE_RESERVE_ENV)
from twinkle_server.exceptions import CheckpointScratchUnavailableError

from twinkle import get_logger

logger = get_logger()
GB = 10**9
_MAX_FREE_DISK_HEADROOM = 10 * GB
_LEASE = '.lease'


def save_reservation_bytes() -> int:
    size_gb = os.environ.get(CHECKPOINT_SCRATCH_SAVE_RESERVE_ENV, CHECKPOINT_SCRATCH_SAVE_RESERVE_DEFAULT_GB)
    return int(size_gb) * GB


def _admission_lock(root: Path) -> FileLock:
    return FileLock(str(root / '.admission.lock'))


def _reclaim_and_count(root: Path) -> int:
    import fcntl

    reserved = 0
    for job in root.glob('checkpoint-*'):
        if job.is_symlink() or not job.is_dir():
            continue
        lease = job / _LEASE
        try:
            with lease.open('rb') as marker:
                try:
                    fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    reserved += int(marker.read() or b'0')
                    continue
                shutil.rmtree(job)
        except FileNotFoundError:
            # Admission is serialized. No rank can have been handed a directory
            # whose creator exited before installing its lease.
            if job.is_dir() and not lease.exists():
                shutil.rmtree(job, ignore_errors=True)
        except OSError:
            logger.warning('Could not reclaim orphaned checkpoint scratch %s', job.name, exc_info=True)
    return reserved


@contextmanager
def reserve_checkpoint_scratch(size: int):
    """Admit a local write against free space and the other writers on this filesystem."""
    import fcntl

    location = Path(os.environ.get(CHECKPOINT_SCRATCH_DIR_ENV) or tempfile.gettempdir())
    root = location.resolve() / f'twinkle-checkpoint-scratch-{os.getuid()}'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f'Checkpoint scratch must be a private directory owned by the server: {root}')
    job = None
    with ExitStack() as resources:
        try:
            with _admission_lock(root):
                reserved = _reclaim_and_count(root)
                disk = shutil.disk_usage(root)
                available = disk.free - reserved
                headroom = min(disk.total // 20, _MAX_FREE_DISK_HEADROOM)
                if available < size + headroom:
                    raise CheckpointScratchUnavailableError(
                        f'Checkpoint scratch needs {size} bytes plus {headroom} bytes of headroom. '
                        f'{max(0, available)} bytes available after pending writes. Retry when space is available.')
                job = Path(tempfile.mkdtemp(prefix='checkpoint-', dir=root))
                marker = resources.enter_context((job / _LEASE).open('x+b'))
                fcntl.flock(marker, fcntl.LOCK_SH)
                marker.write(str(size).encode())
                marker.flush()
                scratch = job / 'data'
                scratch.mkdir()
            yield scratch
        finally:
            if job is not None:
                with _admission_lock(root):
                    try:
                        shutil.rmtree(job)
                    except OSError:
                        logger.warning('Could not remove checkpoint scratch %s', job.name, exc_info=True)


def finish_scratch_write(scratch: Path) -> None:
    # The file data now consumes actual disk blocks. Drop the write estimate but
    # keep the owner's lease until publication or application has finished.
    with _admission_lock(scratch.parent.parent):
        (scratch.parent / _LEASE).write_text('0')


@contextmanager
def pin_checkpoint_scratch(scratch: Path):
    """A rank can outlive its Serve replica. Keep its directory pinned while it runs."""
    import fcntl

    lease = scratch.parent / _LEASE
    with lease.open('rb') as marker:
        fcntl.flock(marker, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if not lease.is_file():
            raise FileNotFoundError('The checkpoint scratch owner has exited')
        yield

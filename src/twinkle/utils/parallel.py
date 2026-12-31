# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import getpass
import hashlib
import inspect
import os
import re
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets.utils.filelock import FileLock


def __getattr__(name: str):
    """Re-export ``FileLock`` lazily so importing this module does not require HF datasets."""
    if name == 'FileLock':
        from datasets.utils.filelock import FileLock
        return FileLock
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# One writable runtime directory for all workers' locks (not created at import);
# TWINKLE_HOME overrides the default per-user temporary directory.
_LOCK_DIR = os.path.abspath(
    os.path.join(
        os.path.expanduser(
            os.environ.get('TWINKLE_HOME') or os.path.join(tempfile.gettempdir(), 'twinkle', getpass.getuser())),
        '.locks'))

# Coordination store port derived from MASTER_PORT so every rank agrees without talking first;
# a collision surfaces as a bind error at store creation, not silent misbehaviour.
_COORD_PORT_OFFSET = int(os.environ.get('TWINKLE_COORD_PORT_OFFSET', 10091))
_COORD_TIMEOUT = timedelta(seconds=int(os.environ.get('TWINKLE_COORD_TIMEOUT', 21600)))
# Client connect retry MUST be bounded: if the master's bind failed no server will exist, so an
# unbounded retry would hang the group on the first flag instead of failing here.
_COORD_CONNECT_TIMEOUT = timedelta(seconds=int(os.environ.get('TWINKLE_COORD_CONNECT_TIMEOUT', 120)))
_store = None
# One sequence per lock name: each repeated round under the same key needs its own flags,
# or round 2 would find round 1's flag set and every rank charges in at once.
_seq = defaultdict(int)


class LockPeerError(RuntimeError):
    """The rank that was supposed to do the work failed, so waiting for it is pointless."""


def _sanitize_lock_name(name: str) -> str:
    r"""Sanitize lock file name for cross-platform compatibility.

    Windows does not allow : / \ * ? " < > | in file names.
    """
    # Replace problematic characters with underscores
    return re.sub(r'[:/\\*?"<>|]', '_', name)


def acquire_lock(lock: FileLock, blocking: bool):
    try:
        if 'blocking' in inspect.signature(lock.acquire).parameters:
            lock.acquire(blocking=blocking)
        else:
            lock.acquire(timeout=(0 if not blocking else None))
        return True
    except TimeoutError:
        return False


def release_lock(lock: FileLock):
    lock.release(force=True)


def _get_session_token() -> str:
    """Return a stable token shared by all ranks in the same training run."""
    return os.environ.get('TWINKLE_SESSION_ID') or str(os.getppid())


def try_claim_once(key: str, *, payload: str = '', namespace: str = 'claim') -> bool:
    """Atomically claim a one-shot slot identified by ``key`` (single-winner).

    Stale claims from a prior session are evicted on first access. Session token:
    ``TWINKLE_SESSION_ID`` env if set, else ``os.getppid()`` (set the env for ray). Falls back
    to ``True`` on any filesystem error -- best-effort idempotency, never a correctness barrier.
    """
    try:
        session = _get_session_token()
        digest = hashlib.md5(_sanitize_lock_name(key).encode('utf-8')).hexdigest()[:16]
        os.makedirs(_LOCK_DIR, exist_ok=True)
        path = os.path.join(_LOCK_DIR, f'{namespace}_{digest}.once')
        return _try_create_claim(path, session, payload)
    except Exception:
        return True


def _try_create_claim(path: str, session: str, payload: str) -> bool:
    # At most one retry after evicting a stale claim.
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, f'{session}\n{payload}'.encode())
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            try:
                with open(path, encoding='utf-8') as f:
                    stored = f.readline().strip()
                if stored == session:
                    return False  # same session, genuine loser
                os.unlink(path)  # stale from prior run → evict
            except FileNotFoundError:
                continue  # another process evicted, retry
            except Exception:
                return False
    return True


class PosixFileLock:
    """POSIX advisory file lock; fork-safe (reopens its fd lazily in a child process)."""

    def __init__(self, path: str):
        import fcntl
        self._path = path
        self._fcntl = fcntl
        self._fd = open(path, 'w')
        self._pid = os.getpid()

    def _ensure_fd(self):
        # After fork, child must reopen so it doesn't share parent's fd state.
        pid = os.getpid()
        if pid != self._pid:
            self._fd = open(self._path, 'w')
            self._pid = pid

    def acquire(self):
        self._ensure_fd()
        self._fcntl.flock(self._fd, self._fcntl.LOCK_EX)

    def release(self):
        self._fcntl.flock(self._fd, self._fcntl.LOCK_UN)

    def close(self):
        self._fd.close()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def __getstate__(self):
        return {'_path': self._path}

    def __setstate__(self, state):
        import fcntl
        self._path = state['_path']
        self._fcntl = fcntl
        self._fd = open(self._path, 'w')
        self._pid = os.getpid()


def _coord_ranks():
    """Rank/world-size of the group sharing one coordination store."""
    return int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))


def _is_local_master() -> bool:
    """Whether this rank writes for its node.

    Ray sets LOCAL_RANK=0 for every worker, so under ray every rank reports True and the node
    tier collapses into 'global master first, then everyone'.
    """
    return int(os.environ.get('LOCAL_RANK', 0)) == 0


def _node_index() -> int:
    """Index of this rank's node. torchrun exports GROUP_RANK; derive it otherwise."""
    group_rank = os.environ.get('GROUP_RANK')
    if group_rank is not None:
        return int(group_rank)
    rank, _ = _coord_ranks()
    return rank // (int(os.environ.get('LOCAL_WORLD_SIZE', 1)) or 1)


def find_free_master_port(retry: int = 100) -> int:
    """Pick a MASTER_PORT whose derived coordination port is free too.

    The store binds MASTER_PORT + _COORD_PORT_OFFSET, so probing MASTER_PORT alone lets two
    concurrent runs collide on the derived port: rank 0 then cannot bind and model construction
    fails while the rendezvous port itself looked free.
    """
    from .network import find_free_port

    for _ in range(retry):
        port = find_free_port()
        try:
            find_free_port(start_port=port + _COORD_PORT_OFFSET, retry=1)
        except RuntimeError:
            continue
        return port
    raise RuntimeError(f'No MASTER_PORT found in {retry} tries whose coordination port '
                       f'(+{_COORD_PORT_OFFSET}) is also free.')


def _get_store():
    """Join the coordination store; a failed join raises.

    Rank 0 serves it; avoids torch.distributed's default process group so the store works long
    before any backend init. Rank 0 must outlive every other user of the store.

    Raising is deliberate: the port is derived from MASTER_PORT, so a rank 0 that cannot bind
    leaves the other ranks reaching another run's server, and degrading only one side to the
    file lock would leave those readers waiting for a flag nobody publishes.
    """
    global _store
    if _store is not None:
        return _store
    rank, _ = _coord_ranks()
    try:
        from torch.distributed import TCPStore

        # world_size=None: nobody blocks waiting for peers; a client retries until rank 0's
        # server is up, bounded by _COORD_CONNECT_TIMEOUT.
        _store = TCPStore(
            os.environ.get('MASTER_ADDR', '127.0.0.1'),
            int(os.environ.get('MASTER_PORT', 29500)) + _COORD_PORT_OFFSET,
            world_size=None,
            is_master=(rank == 0),
            # The master only binds (no peer wait); a client bounds its connect retry so a missing
            # server surfaces here instead of hanging on the first flag.
            timeout=_COORD_TIMEOUT if rank == 0 else _COORD_CONNECT_TIMEOUT,
            wait_for_workers=False)
    except Exception as e:
        raise RuntimeError(
            f'rank {rank} could not join the coordination store ({e}). Its port is MASTER_PORT + '
            f'{_COORD_PORT_OFFSET}, so another run already holds it; start this run with a free MASTER_PORT.') from e
    return _store


def _use_store() -> bool:
    """Whether ranks can be ordered through the store instead of the file lock."""
    _, world_size = _coord_ranks()
    return world_size > 1 and 'MASTER_ADDR' in os.environ and _get_store() is not None


def _wait_for(store, flag):
    store.wait([flag], _COORD_TIMEOUT)
    if store.get(flag) != b'1':
        raise LockPeerError(f'The peer responsible for {flag} failed; refusing to read after it')


@contextmanager
def _ordered_by_store(key: str, sticky: bool):
    """Run the body on every rank, but ordered: global master, then node masters, then the rest."""
    store = _get_store()
    name = _sanitize_lock_name(key)
    if sticky:
        # The key already identifies the result (a repo id), and the work is idempotent, so one
        # flag serves the whole run: a rank arriving after the flag is set just proceeds.
        prefix = f'twinkle/lock/{name}'
    else:
        prefix = f'twinkle/lock/{name}/{_seq[name]}'
        _seq[name] += 1
    global_flag, node_flag = f'{prefix}/global', f'{prefix}/node{_node_index()}'
    rank, _ = _coord_ranks()
    is_global_master, is_local_master = rank == 0, _is_local_master()

    if not is_global_master:
        try:
            # Node masters queue behind the global master, the rest behind their own node master.
            _wait_for(store, global_flag if is_local_master else node_flag)
        except BaseException:
            if is_local_master:
                # Pass the failure down, instead of leaving our own node waiting on a flag that
                # will never be set.
                store.set(node_flag, b'0')
            raise

    ok = False
    try:
        yield
        ok = True
    finally:
        if is_local_master:
            # Publish even on failure: a crashed writer must not hang the readers.
            for flag in ([global_flag, node_flag] if is_global_master else [node_flag]):
                store.set(flag, b'1' if ok else b'0')


@contextmanager
def processing_lock(lock_file: str, sticky: bool = False):
    """Serialize one writer against many readers for the same resource.

    With a shared coordination store, ranks run ordered global master -> node masters -> the
    rest (no filesystem locking, which breaks on network storage); otherwise a file lock where
    the winner writes and the rest wait then read. The store path assumes every rank enters
    this the same number of times with the same key.

    Args:
        lock_file: Identifies the resource being written.
        sticky: Treat the key as naming the result rather than the round; late ranks proceed
            instead of waiting for a fresh flag. For idempotent, content-addressed work (e.g. a
            download); leave off for work repeating under the same key (e.g. preprocessing).
    """
    if _use_store():
        with _ordered_by_store(lock_file, sticky):
            yield
        return

    lock_name = _sanitize_lock_name(lock_file)
    # Imported here, not at module scope, so ``import twinkle.loss`` does not require the whole
    # HF datasets stack when this fallback path never runs.
    from datasets.utils.filelock import FileLock
    os.makedirs(_LOCK_DIR, exist_ok=True)
    lock: FileLock = FileLock(os.path.join(_LOCK_DIR, f'{lock_name}.lock'))  # noqa

    if acquire_lock(lock, False):
        try:
            yield
        finally:
            release_lock(lock)
    else:
        acquire_lock(lock, True)
        release_lock(lock)
        yield

# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import concurrent.futures
import fnmatch
import glob
import inspect
import os
import shutil
from functools import lru_cache
from typing import Any, Callable


def deep_getattr(obj, attr: str, default=None):
    attrs = attr.split('.')
    for a in attrs:
        if obj is None:
            break
        if isinstance(obj, dict):
            obj = obj.get(a, default)
        else:
            obj = getattr(obj, a, default)
    return obj


@lru_cache(maxsize=None)
def signature_info(fn):
    signature = inspect.signature(fn)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    return accepts_kwargs, frozenset(signature.parameters)


def has_signature_parameter(fn, name: str) -> bool:
    return name in signature_info(fn)[1]


def call_with_supported_kwargs(fn, *args, **kwargs):
    accepts_kwargs, parameters = signature_info(fn)
    if not accepts_kwargs:
        kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    return fn(*args, **kwargs)


def copy_files_by_pattern(source_dir, dest_dir, patterns, exclude_patterns=None):
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    if isinstance(patterns, str):
        patterns = [patterns]

    if exclude_patterns is None:
        exclude_patterns = []
    elif isinstance(exclude_patterns, str):
        exclude_patterns = [exclude_patterns]

    def should_exclude_file(file_path, file_name):
        for exclude_pattern in exclude_patterns:
            if fnmatch.fnmatch(file_name, exclude_pattern):
                return True
            rel_file_path = os.path.relpath(file_path, source_dir)
            if fnmatch.fnmatch(rel_file_path, exclude_pattern):
                return True
        return False

    for pattern in patterns:
        pattern_parts = pattern.split(os.path.sep)
        if len(pattern_parts) > 1:
            subdir_pattern = os.path.sep.join(pattern_parts[:-1])
            file_pattern = pattern_parts[-1]

            for root, dirs, files in os.walk(source_dir):
                rel_path = os.path.relpath(root, source_dir)
                if rel_path == '.' or (rel_path != '.' and not fnmatch.fnmatch(rel_path, subdir_pattern)):
                    continue

                for file in files:
                    if fnmatch.fnmatch(file, file_pattern):
                        file_path = os.path.join(root, file)

                        if should_exclude_file(file_path, file):
                            continue

                        target_dir = os.path.join(dest_dir, rel_path)
                        if not os.path.exists(target_dir):
                            os.makedirs(target_dir)
                        dest_file = os.path.join(target_dir, file)

                        if not os.path.exists(dest_file):
                            shutil.copy2(file_path, dest_file)
        else:
            search_path = os.path.join(source_dir, pattern)
            matched_files = glob.glob(search_path)

            for file_path in matched_files:
                if os.path.isfile(file_path):
                    file_name = os.path.basename(file_path)

                    if should_exclude_file(file_path, file_name):
                        continue

                    destination = os.path.join(dest_dir, file_name)
                    if not os.path.exists(destination):
                        shutil.copy2(file_path, destination)


def get_runtime_meta() -> str:
    import platform
    import socket
    import sys
    hostname = 'unknown'
    ip = 'unknown'
    try:
        hostname = socket.gethostname()
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # UDP connect does not actually send packets; resolves outbound iface IP.
            s.connect(('8.8.8.8', 80))
            ip = s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        try:
            ip = socket.gethostbyname(hostname)
        except Exception:
            pass
    rank = os.environ.get('RANK', '?')
    world_size = os.environ.get('WORLD_SIZE', '?')
    local_rank = os.environ.get('LOCAL_RANK', '?')
    lines = [
        f'- **Host**: `{hostname}` (`{ip}`)',
        f'- **Python**: `{platform.python_version()}` @ `{sys.executable}`',
        f'- **Rank**: `{rank}/{world_size}` (local_rank=`{local_rank}`)',
    ]
    return '\n'.join(lines)


def run_sync(async_fn: Callable[..., Any], *args, **kwargs):
    """Run an async function from sync code.

    ``async_fn`` must be a *callable that returns a coroutine*, not an
    already-created coroutine (those are bound to the creating loop).
    """

    def _go():
        return asyncio.run(async_fn(*args, **kwargs))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _go()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_go).result()


#: Env var carrying the JSON-encoded torch-init knobs (seed / determinism / tf32) across the process
#: boundary; ``twinkle.initialize`` publishes it and every Ray worker inherits it.
EXTRA_TORCH_KWARGS_ENV = 'EXTRA_TORCH_KWARGS'


def seed_from_env(default: int = 42) -> int:
    """The configured RNG seed from ``EXTRA_TORCH_KWARGS``, or *default* when it is absent or None."""
    import json
    raw = os.environ.get(EXTRA_TORCH_KWARGS_ENV)
    seed = json.loads(raw).get('seed') if raw else None
    return default if seed is None else int(seed)


def resolve_remote_result(value: Any) -> Any:
    """Wait for one pending remote result without materialising nested stashed references."""
    if hasattr(value, 'result'):
        return value.result()
    if type(value).__module__ == 'ray' and type(value).__name__ == 'ObjectRef':
        import ray
        return ray.get(value)
    return value


def collect(value: Any) -> Any:
    """Resolve a maybe-lazy remote result and any stashed references to their values.

    A method declared ``lazy_collect=True`` returns a pending handle under ray (``.result()``
    materialises it, raising the worker's exception here) and the plain value when it ran in this
    process. Containers are rebuilt recursively, including references inside a stashed result;
    anything else comes back as is. Callers that consume the VALUE route through here.
    """
    if hasattr(value, 'result'):
        return collect(value.result())
    if isinstance(value, list):
        return [collect(item) for item in value]
    if isinstance(value, tuple):
        return tuple(collect(item) for item in value)
    if isinstance(value, dict):
        return {key: collect(item) for key, item in value.items()}
    if type(value).__module__ == 'ray' and type(value).__name__ == 'ObjectRef':
        import ray
        return ray.get(value)
    return value

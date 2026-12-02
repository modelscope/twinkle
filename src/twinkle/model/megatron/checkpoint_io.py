# Copyright (c) ModelScope Contributors. All rights reserved.
"""Transfer checkpoint files on their owning Ray node without using the object store."""
import os
import shutil
from functools import lru_cache
from pathlib import Path


def _copy_checkpoint(local_root: str, name: str, shared_dir: str) -> None:
    """Run on the source rank's Ray node, without touching any model state."""
    source = Path(local_root) / name
    target = Path(shared_dir) / name
    try:
        for root, _, filenames in os.walk(source, onerror=_raise):
            directory = target / Path(root).relative_to(source)
            directory.mkdir(exist_ok=True)
            for filename in filenames:
                with (Path(root) / filename).open('rb') as src, (directory / filename).open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
    finally:
        shutil.rmtree(local_root)


def _raise(error: OSError) -> None:
    raise error


@lru_cache(maxsize=1)
def _checkpoint_writer():
    import ray

    return ray.remote(num_cpus=0, max_retries=0)(_copy_checkpoint)


def _on_rank_node(remote, *args):
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    node_id = ray.get_runtime_context().get_node_id()
    return remote.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)).remote(*args)


def copy_rank_checkpoint(local_root: str, name: str, shared_dir: str):
    return _on_rank_node(_checkpoint_writer(), local_root, name, shared_dir)


def _prefetch_checkpoint(shared_dir: str, local_dir: str, optimizer_name: str) -> None:
    source, target = Path(shared_dir), Path(local_dir)
    optimizer_files = (optimizer_name, optimizer_name + '.json')
    try:
        for name in optimizer_files:
            if not (source / name).is_file():
                raise FileNotFoundError(f'Checkpoint optimizer state is missing: {name}')
        for root, _, filenames in os.walk(source, onerror=_raise):
            directory = target / Path(root).relative_to(source)
            directory.mkdir(parents=True, exist_ok=True)
            for name in filenames:
                if name.startswith('optimizer_rank_') and name not in optimizer_files:
                    continue
                shutil.copyfile(Path(root) / name, directory / name)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


@lru_cache(maxsize=1)
def _checkpoint_reader():
    import ray

    return ray.remote(num_cpus=0, max_retries=0)(_prefetch_checkpoint)


def prefetch_rank_checkpoint(shared_dir: str, local_dir: str, optimizer_name: str):
    return _on_rank_node(_checkpoint_reader(), shared_dir, local_dir, optimizer_name)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Transfer checkpoint files on their owning Ray node without using the object store."""

import os
import shutil
from collections import defaultdict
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
                with (Path(root) / filename).open("rb") as src, (directory / filename).open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
    finally:
        shutil.rmtree(local_root)


def _raise(error: OSError) -> None:
    raise error


@lru_cache(maxsize=2)
def _remote_transfer(function):
    import ray

    return ray.remote(num_cpus=0, max_retries=0)(function)


def _on_rank_node(function, node_id, *args):
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    return _remote_transfer(function).options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)
    ).remote(*args)


def copy_rank_checkpoints(ranks, *, name: str, shared_dir: str):
    for node_id, local_root in ranks:
        yield _on_rank_node(_copy_checkpoint, node_id, local_root, name, shared_dir)


def _prefetch_checkpoint(shared_dir, ranks, load_optimizer):
    """Ranks own separate temporary directories on the same node-local filesystem."""
    source = Path(shared_dir)
    targets = [Path(directory) for directory, _ in ranks]
    try:
        if load_optimizer:
            for directory, optimizer in ranks:
                for name in (optimizer, optimizer + ".json"):
                    shutil.copyfile(source / name, Path(directory) / name)

        for root, _, names in os.walk(source, onerror=_raise):
            relative = Path(root).relative_to(source)
            directories = [target / relative for target in targets]
            for directory in directories:
                directory.mkdir(parents=True, exist_ok=True)
            for name in names:
                if name.startswith("optimizer_rank_"):
                    continue
                local = directories[0] / name
                shutil.copyfile(Path(root) / name, local)
                for directory in directories[1:]:
                    os.link(local, directory / name)
    except BaseException:
        for target in targets:
            shutil.rmtree(target, ignore_errors=True)
        raise


def prefetch_checkpoints(ranks, *, shared_dir: str, load_optimizer: bool):
    by_node = defaultdict(list)
    for node_id, directory, optimizer in ranks:
        by_node[node_id].append((directory, optimizer))
    for node_id, destinations in by_node.items():
        yield _on_rank_node(_prefetch_checkpoint, node_id, shared_dir, destinations, load_optimizer)

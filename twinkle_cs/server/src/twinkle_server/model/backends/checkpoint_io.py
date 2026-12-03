# Copyright (c) ModelScope Contributors. All rights reserved.
"""Transfer checkpoint files on their owning Ray node without using the object store."""

import os
import shutil
import tempfile
from collections import defaultdict
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path

from twinkle import remote_function


class CheckpointPrefetchMixin:
    """Prefetch managed checkpoints on each rank before applying a restore."""

    def checkpoint_optimizer_files(self, checkpoint_dir):
        """Return the optimizer file pattern and any files required privately by this rank."""
        return "optimizer.pt", ()

    @remote_function(dispatch="all", collect="flatten", sync=True, lazy_collect=False, timeout=3600)
    def prefetch_server_checkpoint(self, checkpoint_dir: str, restore_id: str):
        """Reserve a local destination for the server to populate."""
        import ray

        previous = getattr(self, "_server_checkpoint_read", None)
        if previous is not None:
            previous[1].cleanup()
        local = tempfile.TemporaryDirectory(prefix="twinkle-checkpoint-read-", dir="/tmp")
        self._server_checkpoint_read = (restore_id, local)
        pattern, private_files = self.checkpoint_optimizer_files(checkpoint_dir)
        return [(ray.get_runtime_context().get_node_id(), local.name, pattern, private_files)]

    @remote_function(dispatch="all", collect="first", sync=True, lazy_collect=False, timeout=3600)
    def restore_server_checkpoint(self, restore_id: str, *, resume: bool, load_optimizer: bool, **kwargs):
        """Apply a prefetched checkpoint in the normal rank dispatch and backend gate."""
        prepared = getattr(self, "_server_checkpoint_read", None)
        if prepared is None or prepared[0] != restore_id:
            raise RuntimeError("Rank-local checkpoint read does not match the requested restore.")
        _, local = prepared
        try:
            if resume:
                return self.resume_from_checkpoint(local.name, resume_only_model=not load_optimizer, **kwargs)
            return self.load(local.name, load_optimizer=load_optimizer, **kwargs)
        finally:
            local.cleanup()
            self._server_checkpoint_read = None


def _raise(error: OSError) -> None:
    raise error


def _prefetch_checkpoint(shared_dir, ranks, optimizer_pattern, load_optimizer):
    """Ranks own separate temporary directories on the same node-local filesystem."""
    source = Path(shared_dir)
    targets = [Path(directory) for directory, _ in ranks]
    skip_optimizer = not load_optimizer or any(private_files for _, private_files in ranks)
    try:
        if load_optimizer:
            for directory, private_files in ranks:
                for name in private_files:
                    shutil.copyfile(source / name, Path(directory) / name)

        for root, _, names in os.walk(source, onerror=_raise):
            relative = Path(root).relative_to(source)
            directories = [target / relative for target in targets]
            for directory in directories:
                directory.mkdir(parents=True, exist_ok=True)
            for name in names:
                if skip_optimizer and fnmatchcase(str(relative / name), optimizer_pattern):
                    continue
                local = directories[0] / name
                shutil.copyfile(Path(root) / name, local)
                for directory in directories[1:]:
                    os.link(local, directory / name)
    except BaseException:
        for target in targets:
            shutil.rmtree(target, ignore_errors=True)
        raise


@lru_cache(maxsize=1)
def _remote_prefetch():
    import ray

    return ray.remote(num_cpus=0, max_retries=0)(_prefetch_checkpoint)


def prefetch_checkpoints(ranks, *, shared_dir: str, load_optimizer: bool):
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    by_node = defaultdict(list)
    for node_id, directory, pattern, private_files in ranks:
        by_node[node_id, pattern].append((directory, private_files))
    for (node_id, pattern), destinations in by_node.items():
        task = _remote_prefetch().options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False))
        yield task.remote(shared_dir, destinations, pattern, load_optimizer)

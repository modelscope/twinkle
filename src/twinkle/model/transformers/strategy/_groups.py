# Copyright (c) ModelScope Contributors. All rights reserved.
"""Collective process-group construction in a consistent global order."""


def new_node_local_group(distributed, rank, world_size, local_world_size):
    if local_world_size <= 0 or world_size % local_world_size or not 0 <= rank < world_size:
        raise ValueError('Invalid node-local process-group topology')
    if local_world_size == 1:
        return None
    selected = None
    for start in range(0, world_size, local_world_size):
        ranks = list(range(start, start + local_world_size))
        group = distributed.new_group(ranks=ranks)
        if rank in ranks:
            selected = group
    return selected

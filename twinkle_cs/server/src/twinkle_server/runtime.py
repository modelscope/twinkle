# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Any


def init_twinkle_runtime(
    is_mock: bool,
    nproc_per_node: int,
    device_group: Any,
    device_mesh_dict: dict[str, Any],
    *,
    ncpu_proc_per_node: int | None = None,
) -> Any | None:
    """Initialize the Twinkle distributed runtime and build a DeviceMesh; returns ``None``
    for mock backends (CPU-only, no device mesh).

    ``ncpu_proc_per_node`` is forwarded only when provided: Model/Sampler leave it unset,
    Processor passes its own value.
    """
    import twinkle
    from twinkle import DeviceMesh
    from twinkle.infra import _torch_setup

    if is_mock:
        twinkle.initialize(
            mode='ray', nproc_per_node=nproc_per_node, ncpu_proc_per_node=1, groups=[device_group], lazy_collect=False)
        return None

    init_kwargs: dict[str, Any] = {
        'mode': 'ray',
        'nproc_per_node': nproc_per_node,
        'groups': [device_group],
        'lazy_collect': False,
        'extra_torch_kwargs': _torch_setup.from_env(),
    }
    if ncpu_proc_per_node is not None:
        init_kwargs['ncpu_proc_per_node'] = ncpu_proc_per_node
    twinkle.initialize(**init_kwargs)
    if 'mesh_dim_names' in device_mesh_dict:
        return DeviceMesh(**device_mesh_dict)
    return DeviceMesh.from_sizes(**device_mesh_dict)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tensor/process observation helpers; every reduction ends in ``.item()`` (a device sync),
affordable because the profiler only collects on gated steps.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterator, Optional

import torch

__all__ = ['iter_tensors', 'primary_tensor', 'tensor_moments', 'tensor_numel', 'describe_shape', 'memory_stats']


def iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    """Yield every tensor reachable from a forward input/output (tensors, mappings, sequences,
    dataclasses); anything else is skipped.
    """
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_tensors(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from iter_tensors(value)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            yield from iter_tensors(getattr(obj, field.name, None))


def primary_tensor(obj: Any) -> Optional[torch.Tensor]:
    """The first tensor in ``obj``, or None if it carries none."""
    for tensor in iter_tensors(obj):
        return tensor
    return None


def tensor_moments(tensor: torch.Tensor) -> Dict[str, float]:
    """mean / absmax / l2 / std of a tensor, computed in float32; empty tensors return all-zero stats."""
    detached = tensor.detach()
    if detached.numel() == 0:
        return {'mean': 0.0, 'absmax': 0.0, 'l2': 0.0, 'std': 0.0}
    # Reduce in float32 for stability regardless of the stored dtype (bf16/fp16).
    values = detached.float()
    return {
        'mean': values.mean().item(),
        'absmax': values.abs().max().item(),
        'l2': values.norm().item(),
        'std': values.std().item() if values.numel() > 1 else 0.0,
    }


def tensor_numel(obj: Any) -> float:
    """Element count of the primary tensor (0.0 when there is none)."""
    tensor = primary_tensor(obj)
    return float(tensor.numel()) if tensor is not None else 0.0


def describe_shape(obj: Any) -> str:
    """A compact shape descriptor for display, e.g. ``'2x8x1024'`` or ``'(2x8, 4x16)'``."""
    tensors = list(iter_tensors(obj))
    if not tensors:
        return '-'
    if len(tensors) == 1:
        return 'x'.join(str(dim) for dim in tensors[0].shape)
    return '(' + ', '.join('x'.join(str(dim) for dim in t.shape) for t in tensors) + ')'


def memory_stats(*, synchronize: bool = False, device_prefix: str = "cuda") -> dict[str, int]:
    """Raw per-process allocator peaks and host-wide used RAM, in bytes.

    Counters are lifetime peaks (reading never resets); host usage is not process RSS; unsupported
    counters are absent rather than zeroes. ``synchronize`` is an opt-in measurement barrier.
    ``device_prefix`` names the torch device module (default ``cuda``); perf stays free of twinkle imports.
    """
    import psutil

    result = {"cpu_memory_used_bytes": psutil.virtual_memory().used}
    device = getattr(torch, device_prefix, None)
    if device is not None and getattr(device, "is_available", lambda: False)():
        if synchronize:
            device.synchronize()
        for name in ("max_memory_allocated", "max_memory_reserved"):
            counter = getattr(device, name, None)
            if counter is not None:
                result[name + "_bytes"] = counter()
    return result

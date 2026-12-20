# Copyright (c) ModelScope Contributors. All rights reserved.
"""Device IPC handle helpers shared by the checkpoint engines and the vLLM worker extension."""
from __future__ import annotations

import torch
from typing import Optional


def rebuild_ipc(handle, device_id: Optional[int] = None) -> torch.Tensor:
    """Rebuild an accelerator tensor from the handle ``reduce_tensor`` produced, mapping it onto ``device_id``
    when given."""
    func, args = handle
    args = list(args)
    if device_id is not None:
        args[6] = device_id
    return func(*args)


def ipc_handle_signature(handle) -> Optional[tuple]:
    """Identify the memory a handle refers to: two handles map the same device memory when their inner
    fields match. ``None`` when a field cannot be compared."""
    if isinstance(handle, dict):
        # Host shared memory: the name identifies the segment, the size the mapped range.
        return tuple(handle.items())
    try:
        _, args = handle
    except Exception:
        return None
    signature = []
    for value in args:
        if isinstance(value, (bytes, bytearray)):
            signature.append(('bytes', bytes(value)))
        elif isinstance(value, (int, float, bool, str)) or value is None:
            signature.append(('scalar', value))
        else:
            try:
                signature.append(('repr', repr(value)))
            except Exception:
                return None
    return tuple(signature)

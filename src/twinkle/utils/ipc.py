# Copyright (c) ModelScope Contributors. All rights reserved.
import uuid
from typing import Any, Dict, List, Optional

# Rows stay referenced in the exporting worker until the receiver maps their handles and releases
# them; a row is never overwritten by a later export, so concurrent publishes stay valid.
_PUBLISHED_ROWS: Dict[str, Any] = {}


def _owner_actor():
    """The Ray actor owning the exported rows, so a receiver can release them after mapping."""
    try:
        import ray

        if not ray.is_initialized():
            return None
        context = ray.get_runtime_context()
        get_actor_handle = getattr(context, 'get_actor_handle', None)
        if callable(get_actor_handle):
            return get_actor_handle()
        actor = getattr(context, 'current_actor', None)
        return actor() if callable(actor) else actor
    except Exception:
        return None


def release_cuda_ipc_row(row_key: str) -> None:
    _PUBLISHED_ROWS.pop(row_key, None)


def release_cuda_ipc_rows(row_keys: Optional[List[str]] = None) -> None:
    if row_keys is None:
        _PUBLISHED_ROWS.clear()
    else:
        for row_key in row_keys:
            _PUBLISHED_ROWS.pop(row_key, None)


def cuda_ipc_supported() -> bool:
    """Whether this process may publish CUDA tensors through CUDA IPC."""
    from twinkle import Platform

    platform = Platform.get_platform()
    return platform.device_prefix() == 'cuda' and platform.supports_device_ipc()


def _device_uuid(device: Any) -> str:
    import torch

    index = device.index if device.index is not None else torch.cuda.current_device()
    return str(torch.cuda.get_device_properties(index).uuid)


class CudaIpcRef:
    """Picklable handle to a CUDA tensor published by a worker on the same physical GPU."""

    def __init__(self, handle: Any, device_uuid: str, *, row_key: Optional[str] = None, owner: Any = None) -> None:
        self.handle = handle
        self.device_uuid = device_uuid
        self.row_key = row_key
        self.owner = owner

    def rebuild(self) -> Any:
        """Map the published tensor onto the local CUDA device with the matching UUID."""
        import torch

        from twinkle.checkpoint_engine.ipc_handle import rebuild_ipc

        if not isinstance(self.handle, tuple) or len(self.handle) != 2:
            raise ValueError(f'CUDA IPC handle must be a (callable, args) tuple, got {type(self.handle).__name__}')
        _, args = self.handle
        if not isinstance(args, (tuple, list)) or len(args) <= 6 or not isinstance(args[6], int):
            raise ValueError('CUDA IPC handle args must carry an integer device index at position 6.')
        target = None
        for index in range(torch.cuda.device_count()):
            if str(torch.cuda.get_device_properties(index).uuid) == self.device_uuid:
                target = index
                break
        if target is None:
            raise RuntimeError(f'CUDA IPC tensor lives on device {self.device_uuid}, which this worker '
                               'cannot see; teacher and student ranks must share the same GPU.')
        tensor = rebuild_ipc(self.handle, target)
        if self.row_key is not None:
            if self.owner is not None:
                release = self.owner.release_ipc_row.remote(self.row_key)
                if type(release).__module__ == 'ray' and type(release).__name__ == 'ObjectRef':
                    import ray

                    ray.get(release)
            else:
                release_cuda_ipc_row(self.row_key)
        return tensor


def export_cuda_ipc_rows(rows: List[Any]) -> List[CudaIpcRef]:
    """Export CUDA rows through device IPC and keep them alive until the next export."""
    if not cuda_ipc_supported():
        raise RuntimeError('CUDA IPC logits transport requires a CUDA-compatible platform with device IPC support.')
    if not rows:
        return []
    global _PUBLISHED_ROWS
    import torch
    from twinkle import Platform

    Platform.get_platform().ensure_ipc_reducer()
    from torch.multiprocessing.reductions import reduce_tensor

    # Another process reads the memory: wait for the producing kernels before publishing the handle.
    torch.cuda.synchronize(rows[0].device)
    owner = _owner_actor()
    batch_id = uuid.uuid4().hex
    refs = []
    for index, row in enumerate(rows):
        row_key = f'{batch_id}:{index}'
        _PUBLISHED_ROWS[row_key] = row
        refs.append(CudaIpcRef(reduce_tensor(row), _device_uuid(row.device), row_key=row_key, owner=owner))
    return refs

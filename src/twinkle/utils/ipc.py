# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, List

# The most recently published device rows stay referenced in the exporting worker until the next
# publish: the receiver maps the CUDA IPC handle asynchronously during the same training step.
_PUBLISHED_ROWS: List[Any] = []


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

    def __init__(self, handle: Any, device_uuid: str) -> None:
        self.handle = handle
        self.device_uuid = device_uuid

    def rebuild(self) -> Any:
        """Map the published tensor onto the local CUDA device with the matching UUID."""
        import torch

        target = None
        for index in range(torch.cuda.device_count()):
            if str(torch.cuda.get_device_properties(index).uuid) == self.device_uuid:
                target = index
                break
        if target is None:
            raise RuntimeError(f'CUDA IPC tensor lives on device {self.device_uuid}, which this worker '
                               'cannot see; teacher and student ranks must share the same GPU.')
        func, args = self.handle
        list_args = list(args)
        list_args[6] = target
        return func(*list_args)


def export_cuda_ipc_rows(rows: List[Any]) -> List[CudaIpcRef]:
    """Export CUDA rows through device IPC and keep them alive until the next export."""
    if not cuda_ipc_supported():
        raise RuntimeError('CUDA IPC logits transport requires a CUDA-compatible platform with device IPC support.')
    global _PUBLISHED_ROWS
    import torch
    from twinkle import Platform

    Platform.get_platform().ensure_ipc_reducer()
    from torch.multiprocessing.reductions import reduce_tensor

    # Another process reads the memory: wait for the producing kernels before publishing the handle.
    torch.cuda.synchronize(rows[0].device)
    refs = [CudaIpcRef(reduce_tensor(row), _device_uuid(row.device)) for row in rows]
    _PUBLISHED_ROWS = list(rows)
    return refs

# Copyright (c) ModelScope Contributors. All rights reserved.
import uuid
from typing import Any, Dict, List, Optional

# Rows stay referenced in the exporting worker until the receiver maps their handles and releases
# them; a row is never overwritten by a later export, so concurrent publishes stay valid.
_PUBLISHED_ROWS: Dict[str, Any] = {}


class VocabParallelRow:
    """One response row whose logits are kept as one shard per TP rank."""

    def __init__(self, shards: List[Any]) -> None:
        self.shards = tuple(shards)

    @property
    def tp_size(self) -> int:
        return len(self.shards)

    def local(self, tp_rank: int) -> Any:
        if tp_rank < 0 or tp_rank >= len(self.shards):
            raise ValueError(f'vocab-parallel row has {len(self.shards)} shards, cannot select TP rank {tp_rank}.')
        return self.shards[tp_rank]

    def refs(self) -> List['CudaIpcRef']:
        return [shard for shard in self.shards if isinstance(shard, CudaIpcRef)]

    def release(self) -> None:
        refs = self.refs()
        if refs:
            release_cuda_ipc_refs(refs)

    def materialize_all(self, *, device=None, dtype=None, release: bool = True):
        """Materialize every shard, concatenate along vocab, and release the IPC refs."""
        import torch

        refs = self.refs()
        try:
            shards = [
                _materialize_transport_value(shard, device=device, dtype=dtype, materialize_vocab_rows=True)
                for shard in self.shards
            ]
        finally:
            if release:
                release_cuda_ipc_refs(refs)
        shards = [shard if torch.is_tensor(shard) else torch.as_tensor(shard) for shard in shards]
        if not shards:
            return torch.empty((0, ), device=device)
        result = shards[0] if len(shards) == 1 else torch.cat(shards, dim=-1)
        if dtype is not None and result.dtype != dtype:
            result = result.to(dtype=dtype)
        return result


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


def release_cuda_ipc_refs(refs: List['CudaIpcRef']) -> None:
    """Release a batch of exported rows, grouping remote releases by owning actor."""
    local_keys: List[str] = []
    by_owner: Dict[Any, List[str]] = {}
    for ref in refs:
        if ref.row_key is None:
            continue
        if ref.owner is None:
            local_keys.append(ref.row_key)
        else:
            by_owner.setdefault(ref.owner, []).append(ref.row_key)
    if local_keys:
        release_cuda_ipc_rows(local_keys)
    for owner, row_keys in by_owner.items():
        try:
            owner.release_ipc_rows.remote(row_keys)
        except Exception:
            # The owning actor is already gone, so its rows cannot leak anymore.
            pass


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
        return rebuild_ipc(self.handle, target)


def export_cuda_ipc_rows(rows: List[Any]) -> List[CudaIpcRef]:
    """Export CUDA rows through device IPC; the consumer batch releases them after mapping."""
    if not cuda_ipc_supported():
        raise RuntimeError('CUDA IPC logits transport requires a CUDA-compatible platform with device IPC support.')
    if not rows:
        return []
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


def _transport_device(*values):
    import torch

    fallback = None
    for value in values:
        found = None
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu':
                return value.device
            fallback = fallback or value.device
        elif isinstance(value, dict):
            found = _transport_device(*value.values())
        elif isinstance(value, (list, tuple)):
            found = _transport_device(*value)
        if found is not None and found.type != 'cpu':
            return found
        fallback = fallback or found
    return fallback


def _collect_transport_refs(value, refs, *, include_vocab_rows: bool = False):
    if isinstance(value, CudaIpcRef):
        refs.append(value)
    elif isinstance(value, VocabParallelRow):
        if include_vocab_rows:
            for shard in value.shards:
                _collect_transport_refs(shard, refs, include_vocab_rows=True)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_transport_refs(item, refs, include_vocab_rows=include_vocab_rows)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_transport_refs(item, refs, include_vocab_rows=include_vocab_rows)
    return refs


def _materialize_transport_value(value,
                                 *,
                                 device=None,
                                 dtype=None,
                                 move_tensors: bool = True,
                                 materialize_vocab_rows: bool = False):
    import numpy as np
    import torch

    if isinstance(value, VocabParallelRow):
        return value.materialize_all(device=device, dtype=dtype, release=False) if materialize_vocab_rows else value
    if isinstance(value, CudaIpcRef):
        tensor = value.rebuild()
        if device is not None and tensor.device != device:
            tensor = tensor.to(device)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'biufc':
            return value
        try:
            tensor = torch.from_numpy(value)
        except (TypeError, ValueError):
            return value
        if move_tensors and device is not None and tensor.device != device:
            if device.type != 'cpu' and tensor.device.type == 'cpu':
                staged = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
                staged.copy_(tensor)
                tensor = staged
            tensor = tensor.to(device)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor
    if isinstance(value, torch.Tensor):
        if not move_tensors:
            return value
        if device is not None and value.device != device:
            if value.device.type == 'cpu' and device.type != 'cpu' and not value.requires_grad:
                staged = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                staged.copy_(value)
                value = staged
            value = value.to(device)
        if dtype is not None and value.dtype != dtype:
            value = value.to(dtype=dtype)
        return value
    if isinstance(value, list):
        return [
            _materialize_transport_value(
                item,
                device=device,
                dtype=dtype,
                move_tensors=move_tensors,
                materialize_vocab_rows=materialize_vocab_rows) for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _materialize_transport_value(
                item,
                device=device,
                dtype=dtype,
                move_tensors=move_tensors,
                materialize_vocab_rows=materialize_vocab_rows) for item in value)
    if isinstance(value, dict):
        return {
            key:
            _materialize_transport_value(
                item,
                device=device,
                dtype=dtype,
                move_tensors=move_tensors,
                materialize_vocab_rows=materialize_vocab_rows)
            for key, item in value.items()
        }
    return value


def materialize_transport_value(value, *, device=None, dtype=None, move_tensors: bool = True):
    """Turn an encoded response-row transport payload into ordinary tensors.

    CUDA IPC refs are mapped onto the target device and released after materialization, even when
    materialization fails partway. Only numeric numpy arrays are converted; other values are left
    untouched.
    """
    refs = _collect_transport_refs(value, [], include_vocab_rows=True)
    try:
        return _materialize_transport_value(
            value, device=device, dtype=dtype, move_tensors=move_tensors, materialize_vocab_rows=True)
    finally:
        release_cuda_ipc_refs(refs)


def materialize_transport_kwargs(kwargs, *contexts):
    """Materialize response-row transport payloads in loss kwargs before loss dispatch.

    This handles only transport encodings (CUDA IPC row refs and CPU numpy rows); unrelated
    kwargs are returned as-is. All IPC rows of the batch are released in one batch after
    materialization, including when an exception interrupts it.
    """
    if not kwargs:
        return kwargs
    refs = []
    for value in kwargs.values():
        _collect_transport_refs(value, refs)
    device = _transport_device(*contexts)
    try:
        return {
            key: _materialize_transport_value(value, device=device, move_tensors=False)
            for key, value in kwargs.items()
        }
    finally:
        release_cuda_ipc_refs(refs)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Versioned, little-endian C-order tensor storage for multimodal features."""
from __future__ import annotations

import base64
import math
import numpy as np
import sys
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator
from typing import Any, Literal, get_args

_Format = Literal['twinkle.tensor.v1']
TENSOR_FORMAT, = get_args(_Format)
_MAX_RANK = 8
_MAX_BYTES = 256 * 1024 * 1024
_DType = Literal['bool', 'uint8', 'uint16', 'uint32', 'uint64', 'int8', 'int16', 'int32', 'int64', 'float16',
                 'bfloat16', 'float32', 'float64']


def _storage_dtype(dtype: str) -> np.dtype:
    # NumPy has no built-in bfloat16; transport the bits without rounding.
    return np.dtype('uint16' if dtype == 'bfloat16' else dtype).newbyteorder('<')


def _byte_count(dtype: str, shape: list[int]) -> int:
    if dtype not in get_args(_DType):
        raise ValueError(f'unsupported tensor dtype: {dtype}')
    if len(shape) > _MAX_RANK or any(dim < 0 for dim in shape):
        raise ValueError(f'invalid tensor shape: {shape}')
    itemsize = _storage_dtype(dtype).itemsize
    # Bound strides even for empty tensors, where the element count alone is zero.
    if math.prod(max(dim, 1) for dim in shape) * itemsize > _MAX_BYTES:
        raise ValueError(f'tensor exceeds {_MAX_BYTES} bytes')
    return math.prod(shape) * itemsize


class TensorPayload(BaseModel):
    """Validate metadata without allocating decoded tensor storage on the router."""

    model_config = ConfigDict(extra='forbid', frozen=True, revalidate_instances='always')

    format: _Format
    dtype: _DType
    shape: list[StrictInt] = Field(max_length=_MAX_RANK)
    data: StrictStr

    @model_validator(mode='after')
    def _validate_length(self) -> TensorPayload:
        size = _byte_count(self.dtype, self.shape)
        padding = (-size) % 3
        if len(self.data) != 4 * ((size + 2) // 3) or self.data[-3:].count('=') != padding:
            raise ValueError('tensor data length does not match dtype and shape')
        return self


def is_tensor_payload(value: Any) -> bool:
    """Only the explicit version marker identifies a tensor on the wire."""
    return isinstance(value, TensorPayload) or (isinstance(value, dict) and value.get('format') == TENSOR_FORMAT)


def encode_tensor(value: Any) -> TensorPayload | None:
    """Encode a dense torch tensor or NumPy array, leaving legacy lists to their caller."""
    torch = sys.modules.get('torch')
    if isinstance(value, np.ndarray):
        dtype = value.dtype.name
        if dtype == 'bfloat16':
            value = value.view(np.dtype('uint16').newbyteorder(value.dtype.byteorder))
    elif torch is not None and isinstance(value, torch.Tensor):
        dtype = str(value.dtype).removeprefix('torch.')
    else:
        return None

    shape = list(value.shape)
    _byte_count(dtype, shape)
    if not isinstance(value, np.ndarray):
        value = value.detach().cpu().resolve_neg()
        if dtype == 'bfloat16':
            value = value.view(torch.uint16)
        value = value.numpy()
    storage = np.ascontiguousarray(value, dtype=_storage_dtype(dtype))
    data = base64.b64encode(storage).decode('ascii')
    return TensorPayload(format=TENSOR_FORMAT, dtype=dtype, shape=shape, data=data)


def decode_tensor(payload: TensorPayload | dict[str, Any]) -> Any:
    """Return writable CPU storage; keep bfloat16 compact on lightweight clients."""
    payload = TensorPayload.model_validate(payload)
    raw = base64.b64decode(payload.data, validate=True)
    if len(raw) != _byte_count(payload.dtype, payload.shape):
        raise ValueError('decoded tensor byte length does not match dtype and shape')
    dtype = _storage_dtype(payload.dtype)
    array = np.frombuffer(raw, dtype=dtype).astype(dtype.newbyteorder('=')).reshape(payload.shape)
    try:
        import torch
    except ImportError:
        if payload.dtype == 'bfloat16':
            from ml_dtypes import bfloat16
            return array.view(bfloat16)
        return array

    tensor = torch.from_numpy(array)
    return tensor.view(torch.bfloat16) if payload.dtype == 'bfloat16' else tensor

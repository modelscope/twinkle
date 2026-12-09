# Copyright (c) ModelScope Contributors. All rights reserved.
"""Compact wire form for the per-token MoE routing a sampler exports.

Rows are ``[seq_len, num_layers, topk]`` expert ids, so a JSON list spends ~3.5 bytes per id.
The wire instead carries base64 of the raw little-endian rows plus dtype and shape -- the
``{dtype, shape, data}`` envelope the wire schema is heading for -- in the narrowest dtype the
values fit (verl's vLLM path hands uint8/uint16 arrays, miles decodes base64 rows and widens
them on the trainer side).
"""
from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ['encode_routed_experts', 'decode_routed_experts']


def _wire_dtype(rows: np.ndarray) -> np.dtype:
    """Narrowest dtype holding every id; negative ids (padding rows) need a signed one."""
    if rows.size == 0:
        return np.dtype(np.uint8)
    return np.result_type(np.min_scalar_type(int(rows.min())), np.min_scalar_type(int(rows.max())))


def encode_routed_experts(routed_experts: Any) -> dict | None:
    """``[seq_len, num_layers, topk]`` rows -> ``{'dtype', 'shape', 'data'}``; ``None`` passes through."""
    if routed_experts is None:
        return None
    rows = np.asarray(routed_experts)
    payload = np.ascontiguousarray(rows, dtype=_wire_dtype(rows))
    return {
        'dtype': payload.dtype.name,
        'shape': list(payload.shape),
        'data': base64.b64encode(payload.tobytes()).decode('ascii'),
    }


def decode_routed_experts(payload: Any) -> np.ndarray | None:
    """Inverse of :func:`encode_routed_experts`; accepts the envelope as a mapping or its model."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        payload = payload.model_dump()
    rows = np.frombuffer(base64.b64decode(payload['data']), dtype=np.dtype(payload['dtype']))
    return rows.reshape(payload['shape'])

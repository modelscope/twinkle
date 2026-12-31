# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from typing import Any

_PRECOLLATED_MARKER = '__precollated__'
_SAMPLE_COUNT_KEY = '__sample_count__'


def make_precollated_batch(batch: dict, sample_count: int) -> dict:
    """Mark a worker-collated batch as ready for the actor-side pipeline tail."""
    if isinstance(sample_count, bool) or int(sample_count) <= 0:
        raise ValueError(f'sample_count must be positive, got {sample_count!r}')
    item = dict(batch)
    item[_PRECOLLATED_MARKER] = True
    item[_SAMPLE_COUNT_KEY] = int(sample_count)
    return item


def is_precollated_batch(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get(_PRECOLLATED_MARKER))


def is_precollated(inputs: Any) -> bool:
    return (isinstance(inputs, (list, tuple)) and bool(inputs) and all(is_precollated_batch(item) for item in inputs))


def precollated_sample_counts(inputs: list[dict]) -> list[int] | None:
    if not inputs or not all(is_precollated_batch(item) for item in inputs):
        return None
    counts = []
    for item in inputs:
        raw = item.get(_SAMPLE_COUNT_KEY)
        if isinstance(raw, bool) or raw is None or int(raw) <= 0 or int(raw) != raw:
            raise ValueError(f'{_SAMPLE_COUNT_KEY} must be a positive integer, got {raw!r}')
        counts.append(int(raw))
    return counts


def _strip_precollated_metadata(item: dict) -> dict:
    batch = dict(item)
    batch.pop(_PRECOLLATED_MARKER, None)
    batch.pop(_SAMPLE_COUNT_KEY, None)
    return batch


def _move_packed_seq_params(packed, device):
    if packed is None:
        return None
    # Fields sharing one tensor must keep sharing it after the move: TE's no-load-balance THD
    # self-attention asserts cu_seqlens_q is cu_seqlens_kv, and .to(device) copies per call.
    moved = []
    for name in ('cu_seqlens_q', 'cu_seqlens_kv', 'cu_seqlens_q_padded', 'cu_seqlens_kv_padded', 'seq_idx'):
        value = getattr(packed, name, None)
        if torch.is_tensor(value):
            target = next((result for source, result in moved if source is value), None)
            if target is None:
                target = value.to(device)
                moved.append((value, target))
            setattr(packed, name, target)
    return packed

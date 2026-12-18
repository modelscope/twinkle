# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from typing import Any

from twinkle import Platform
from twinkle.utils.torch_utils import to_device


class PrecollatedBatch(dict):
    """A batch whose worker-safe CPU processing is already complete."""
    marker = '__precollated__'
    sample_count_key = '__sample_count__'


def make_precollated_batch(batch: dict, sample_count: int) -> PrecollatedBatch:
    """Attach complete metadata, including metadata that survives plain-dict transport."""
    if isinstance(sample_count, bool) or int(sample_count) <= 0:
        raise ValueError(f'sample_count must be positive, got {sample_count!r}')
    item = PrecollatedBatch(batch)
    item[PrecollatedBatch.marker] = True
    item[PrecollatedBatch.sample_count_key] = int(sample_count)
    return item


def is_precollated_batch(value: Any) -> bool:
    return isinstance(value, PrecollatedBatch) or (isinstance(value, dict) and bool(value.get(PrecollatedBatch.marker)))


def precollated_sample_counts(inputs: list[dict]) -> list[int] | None:
    if not inputs or not all(is_precollated_batch(item) for item in inputs):
        return None
    counts = []
    for item in inputs:
        raw = item.get(PrecollatedBatch.sample_count_key)
        if isinstance(raw, bool) or raw is None or int(raw) <= 0 or int(raw) != raw:
            raise ValueError(f'{PrecollatedBatch.sample_count_key} must be a positive integer, got {raw!r}')
        counts.append(int(raw))
    return counts


def _strip_precollated_metadata(item: dict) -> dict:
    batch = dict(item)
    batch.pop(PrecollatedBatch.marker, None)
    batch.pop(PrecollatedBatch.sample_count_key, None)
    return batch


def _move_packed_seq_params(packed, device):
    if packed is None:
        return None
    for name in ('cu_seqlens_q', 'cu_seqlens_kv', 'cu_seqlens_q_padded', 'cu_seqlens_kv_padded', 'seq_idx'):
        value = getattr(packed, name, None)
        if torch.is_tensor(value):
            setattr(packed, name, value.to(device))
    return packed


class PrecollateMixin:
    """DataLoader-worker prefetch support for ``InputProcessor``."""

    def _process_precollated(self, inputs: list[dict], **kwargs):
        batch = _strip_precollated_metadata(inputs[0])
        return self._finish_precollated([batch], **kwargs)

    def _process_precollated_list(self, inputs: list[dict], **kwargs):
        if len(inputs) == 1:
            return self._process_precollated(inputs, **kwargs)
        outputs = []
        for item in inputs:
            output = self._process_precollated([item], **kwargs)
            outputs.extend(output if isinstance(output, list) else [output])
        return outputs

    def precollate_rows(self, inputs: list[dict], **kwargs) -> list[PrecollatedBatch]:
        """Stop after CPU collation; the actor owns rank- and model-dependent processing."""
        if kwargs.get('micro_batch_size') is not None or kwargs.get('micro_batch_plan') is not None:
            raise ValueError('precollate_rows collates one batch per call; micro-batching belongs to the actor')
        rows = list(inputs)
        sample_count = len(rows)
        kwargs = {**kwargs, 'to_device': False}
        for pipe in self.worker_pipeline:
            rows = pipe(rows, **kwargs)
        outputs = [rows] if isinstance(rows, dict) else list(rows)
        if len(outputs) != 1:
            raise ValueError(f'precollate_rows expects one collated batch, got {len(outputs)}')
        return [make_precollated_batch(outputs[0], sample_count)]

    def _finish_precollated(self, inputs: list[dict], **kwargs):
        """Run the rank-local pipeline tail and move the batch to the actor's device."""
        kwargs = {**kwargs, 'precollated': True}
        inputs = [_strip_precollated_metadata(item) for item in inputs]
        for pipe in self.actor_pipeline:
            inputs = pipe(inputs, **kwargs)
        was_mapping = isinstance(inputs, dict)
        items = [inputs] if was_mapping else inputs
        device = Platform.get_local_device()
        for item in items:
            if item.get('packed_seq_params') is not None:
                item['packed_seq_params'] = _move_packed_seq_params(item['packed_seq_params'], device)
        items = [to_device(item, device) for item in items]
        return items[0] if was_mapping else items

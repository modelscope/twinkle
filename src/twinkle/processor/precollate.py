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


def is_precollated_batch(value: Any) -> bool:
    return isinstance(value, PrecollatedBatch) or (isinstance(value, dict) and bool(value.get(PrecollatedBatch.marker)))


def precollated_sample_counts(inputs: list[dict]) -> list[int] | None:
    if not inputs or not all(is_precollated_batch(item) for item in inputs):
        return None
    if len(inputs) > 1 and any(PrecollatedBatch.sample_count_key not in item for item in inputs):
        raise ValueError(f'{PrecollatedBatch.sample_count_key} is required for multiple precollated batches')
    return [int(item.get(PrecollatedBatch.sample_count_key, 1)) for item in inputs]


def _move_packed_seq_params(packed, device):
    if packed is None:
        return None
    for name in ('cu_seqlens_q', 'cu_seqlens_kv', 'cu_seqlens_q_padded', 'cu_seqlens_kv_padded', 'seq_idx'):
        value = getattr(packed, name, None)
        if torch.is_tensor(value):
            setattr(packed, name, value.to(device))
    if packed.total_tokens is not None:
        packed.__post_init__()
    return packed


class PrecollateMixin:
    """DataLoader-worker prefetch support for ``InputProcessor``."""

    def _process_precollated(self, inputs: list[dict], **kwargs):
        batch = dict(inputs[0])
        batch.pop(PrecollatedBatch.marker, None)
        batch.pop(PrecollatedBatch.sample_count_key, None)
        outputs = self._finish_precollated([batch], **kwargs)
        if self.framework == 'transformers' and len(outputs) == 1:
            return outputs[0]
        return outputs

    def _process_precollated_list(self, inputs: list[dict], **kwargs):
        if len(inputs) == 1:
            return self._process_precollated(inputs, **kwargs)
        outputs = []
        for item in inputs:
            output = self._process_precollated([item], **kwargs)
            outputs.extend(output if isinstance(output, list) else [output])
        return outputs

    def precollate_rows(self, inputs: list[dict], **kwargs) -> list[dict]:
        """Stop after CPU collation; the actor owns rank- and model-dependent processing."""
        sample_count = len(inputs)
        kwargs = {**kwargs, 'to_device': False}
        for pipe in self.process_pipeline:
            if pipe.__name__ == 'pad_cp':
                continue
            inputs = pipe(inputs, **kwargs)
            if pipe.__name__ == 'collate_fn':
                break
        outputs = [inputs] if isinstance(inputs, dict) else inputs
        for item in outputs:
            item.setdefault(PrecollatedBatch.sample_count_key, sample_count)
        return outputs

    def _finish_precollated(self, inputs: list[dict], **kwargs) -> list[dict]:
        """Run the rank-local pipeline tail and move the batch to the actor's device."""
        kwargs = {**kwargs, 'precollated': True}
        for item in inputs:
            item.pop(PrecollatedBatch.marker, None)
            item.pop(PrecollatedBatch.sample_count_key, None)
        seen_boundary = False
        for pipe in self.process_pipeline:
            if not seen_boundary:
                seen_boundary = pipe.__name__ == 'collate_fn'
                continue
            inputs = pipe(inputs, **kwargs)
        if not seen_boundary:
            raise RuntimeError('InputProcessor pipeline is missing collate_fn')
        if isinstance(inputs, dict):
            inputs = [inputs]
        device = Platform.get_local_device()
        for item in inputs:
            if item.get('packed_seq_params') is not None:
                item['attention_mask'] = None
                item['packed_seq_params'] = _move_packed_seq_params(item['packed_seq_params'], device)
        return [to_device(item, device) for item in inputs]

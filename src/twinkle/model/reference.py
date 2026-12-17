# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch

from twinkle import remote_function
from twinkle.perf import timed
from twinkle.processor.precollate import precollated_sample_counts
from twinkle.utils import pad_and_stack_tensors
from twinkle.utils.rl_tensor_utils import flatten_row_groups


class ReferenceLogpsMixin:
    """Model capability for probing a shared reference while keeping its adapter disabled."""

    @remote_function(dispatch='slice_dp', collect='none')
    @timed
    def forward_only_logps(self, *, inputs, **kwargs):
        kwargs['compute_loss'] = False
        kwargs['output_fields'] = ('logps', )
        kwargs['return_logits'] = False
        logps = self.forward_only(inputs=inputs, **kwargs)['logps']
        if isinstance(logps, list):
            logps = pad_and_stack_tensors(logps)
        return logps

    def _merge_reference_logps(self, inputs, kwargs, *, adapter_name=None, loss_key=None, task=None):
        if not kwargs.pop('compute_reference', False):
            return
        adapter_name = adapter_name or kwargs.get('adapter_name', self._get_default_group())
        loss_key = loss_key if loss_key is not None else kwargs.get('loss_key')
        task = task or kwargs.get('task', 'causal_lm')
        outputs = self.forward_only(
            inputs=_copy_forward_inputs(inputs),
            compute_loss=False,
            disable_lora=True,
            adapter_name=adapter_name,
            task=task,
            loss_key=loss_key,
        )
        logps = outputs.get('logps')
        counts = precollated_sample_counts(inputs)
        if logps is not None and counts is not None and len(counts) > 1:
            rows = flatten_row_groups(logps)
            if sum(counts) != len(rows):
                raise ValueError(f'{self.__class__.__name__} returned {len(rows)} reference rows, '
                                 f'but precollated sample_count totals {sum(counts)}')
            logps = []
            offset = 0
            for count in counts:
                logps.append(rows[offset:offset + count])
                offset += count
        if logps is not None:
            kwargs['ref_logps'] = logps


def _copy_forward_inputs(value):
    """Copy container mappings and tensors a forward may mutate in place."""
    if isinstance(value, dict):
        copied = dict(value)
        for key in ('position_ids', ):
            if torch.is_tensor(copied.get(key)):
                copied[key] = copied[key].clone()
        return copied
    if isinstance(value, list):
        return [_copy_forward_inputs(item) for item in value]
    return value

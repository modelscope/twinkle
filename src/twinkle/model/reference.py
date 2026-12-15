# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import copy
import torch
from contextlib import contextmanager
from peft import PeftModel

from twinkle import remote_function
from twinkle.perf import timed
from twinkle.processor.precollate import PrecollatedBatch, precollated_sample_counts
from twinkle.utils import pad_and_stack_tensors, selective_log_softmax
from twinkle.utils.rl_tensor_utils import flatten_row_groups


class ReferenceLogpsMixin:
    """Per-worker logps return path for same-mesh reference-to-policy handoff."""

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


def compute_reference_logps(model, inputs, **kwargs):
    """Run the adapter-disabled reference forward used by shared-reference DPO."""
    outputs = model.forward_only(
        inputs=copy.deepcopy(inputs),
        compute_loss=False,
        disable_lora=True,
        **kwargs,
    )
    logps = outputs.get('logps')
    counts = precollated_sample_counts(inputs)
    if logps is None or counts is None or len(counts) == 1:
        return logps
    rows = flatten_row_groups(logps)
    if sum(counts) != len(rows):
        raise ValueError(f'{model.__class__.__name__} returned {len(rows)} reference rows, '
                         f'but {PrecollatedBatch.sample_count_key} totals {sum(counts)}')
    outputs = []
    offset = 0
    for count in counts:
        outputs.append(rows[offset:offset + count])
        offset += count
    return outputs


def merge_reference_logps(model, inputs, kwargs, *, forward_only=False, **forward_kwargs):
    """Move a requested shared-reference forward into the current actor call."""
    requested = kwargs.pop('compute_reference', False)
    if requested and not forward_only:
        ref_logps = compute_reference_logps(model, inputs, **forward_kwargs)
        if ref_logps is not None:
            kwargs['ref_logps'] = ref_logps


def resolve_reference_merge(model, inputs, kwargs, *, forward_only, **forward_kwargs):
    """Use one schedule for shared-reference DPO when pipeline parallelism is disabled."""
    requested = kwargs.get('compute_reference', False)
    single_schedule = requested and not forward_only and (model.device_mesh.pp_world_size or 1) == 1
    if requested and not single_schedule:
        merge_reference_logps(model, inputs, kwargs, forward_only=forward_only, **forward_kwargs)
    else:
        kwargs.pop('compute_reference', None)
    return single_schedule


def reference_logps_from_output(output_tensor, labels, batch, processor, temperature=1.0):
    """Derive per-token reference logps with the same CP/packed layout as the policy."""
    loss_mask = labels != -100
    masked_labels = labels.clone()
    masked_labels[~loss_mask] = 0
    if temperature != 1.0:
        output_tensor = output_tensor / temperature
    logps = selective_log_softmax(output_tensor, masked_labels)
    packed = batch.get('packed_seq_params')
    cu_seqlens_q = getattr(packed, 'cu_seqlens_q', None) if packed is not None else None
    logps = processor.postprocess_tensor_cp(logps, cu_seqlens=cu_seqlens_q)
    unpack_inputs = {'labels': processor.postprocess_tensor_cp(labels, cu_seqlens=cu_seqlens_q)}
    position_ids = batch.get('position_ids')
    if position_ids is not None:
        if position_ids.dim() == 3:
            position_ids = position_ids[0]
        unpack_inputs['position_ids'] = processor.postprocess_tensor_cp(position_ids, cu_seqlens=cu_seqlens_q)
    _, outputs = processor.unpack_packed_sequences(unpack_inputs, {'logps': logps})
    return outputs['logps']


@contextmanager
def _eval_scope(model):
    modules = {module: module.training for module in model.modules()}
    try:
        model.eval()
        yield
    finally:
        for module, training in modules.items():
            module.training = training


def run_reference_forward(model, unwrapped_model, model_kwargs, *, labels, batch, processor, temperature=1.0):
    """Run the adapter-disabled reference inside an existing mcore forward step."""
    adapter_context = (
        unwrapped_model.disable_adapter() if isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
    with torch.no_grad(), _eval_scope(model), adapter_context:
        output_tensor = model(**copy.deepcopy(model_kwargs))
    return reference_logps_from_output(output_tensor, labels, batch, processor, temperature)

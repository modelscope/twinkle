# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import torch
from contextlib import contextmanager
from peft import PeftModel

from twinkle.model.reference import _copy_forward_inputs
from twinkle.utils import selective_log_softmax


def can_use_native_loss(forward_only, compute_loss, return_logits, task, labels, temperature, output_fields,
                        unwrapped_model):
    """Whether mcore can return per-token CE directly for a reference-only probe."""
    return (forward_only and not compute_loss and not return_logits and task == 'causal_lm' and labels is not None
            and temperature == 1.0 and 'entropies' not in output_fields
            and not getattr(unwrapped_model.config, 'mtp_num_layers', 0))


def token_logps_from_logits(output_tensor, labels, temperature=1.0, *, return_entropy=False):
    """Extract per-token logps from vocabulary logits with shared masking semantics."""
    if output_tensor.shape[:-1] != labels.shape:
        raise ValueError('logits and labels must agree on the batch/sequence shape; got '
                         f'logits={tuple(output_tensor.shape)} labels={tuple(labels.shape)}')
    masked_labels = labels.clone()
    masked_labels[labels == -100] = 0
    if temperature != 1.0:
        output_tensor = output_tensor / temperature
    if return_entropy:
        return selective_log_softmax(output_tensor, masked_labels, return_entropy=True)
    return selective_log_softmax(output_tensor, masked_labels), None


def reference_logps_from_output(output_tensor, labels, batch, processor, temperature=1.0):
    """Derive per-token reference logps with the same CP/packed layout as the policy."""
    logps, _ = token_logps_from_logits(output_tensor, labels, temperature)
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
    """Run the adapter-disabled reference inside an existing causal-LM mcore forward step."""
    if labels is None:
        raise ValueError('shared-reference forward requires token-level labels')
    adapter_context = (
        unwrapped_model.disable_adapter() if isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
    with torch.no_grad(), _eval_scope(model), adapter_context:
        output_tensor = model(**_copy_forward_inputs(model_kwargs))
    return reference_logps_from_output(output_tensor, labels, batch, processor, temperature)

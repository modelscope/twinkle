# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import torch
from contextlib import contextmanager
from peft import PeftModel

from twinkle import remote_function
from twinkle.perf import timed
from twinkle.processor.precollate import precollated_sample_counts
from twinkle.utils import pad_and_stack_tensors, selective_log_softmax
from twinkle.utils.rl_tensor_utils import flatten_row_groups


def _same_device_mesh(policy_mesh, reference_mesh) -> bool:
    """Whether two meshes map identical data-rank shards onto their workers."""
    if policy_mesh is None or reference_mesh is None:
        return False
    attrs = (
        'world_size',
        'data_world_size',
        'dp_world_size',
        'fsdp_world_size',
        'tp_world_size',
        'pp_world_size',
        'cp_world_size',
        'ep_world_size',
        'etp_world_size',
        'vpp_size',
        'ulysses_size',
        'sequence_parallel',
        'order',
        'mesh_dim_names',
    )
    return all(getattr(policy_mesh, name, None) == getattr(reference_mesh, name, None) for name in attrs)


def _precollated_slices(inputs, counts):
    parts = []
    offset = 0
    for count in counts:
        parts.append(slice(offset, offset + count))
        offset += count
    return parts


def _split_reference_output(outputs, *, inputs, policy, use_shards):
    if outputs is None:
        return None
    counts = precollated_sample_counts(inputs)
    if counts is None:
        return outputs
    parts = _precollated_slices(inputs, counts)
    if use_shards and isinstance(outputs, list) and all(callable(getattr(item, 'split', None)) for item in outputs):
        data_world_size = policy.device_mesh.data_world_size
        if len(inputs) % data_world_size:
            raise ValueError('The precollated micro-batch count must be divisible by model DP.')
        if len(outputs) != data_world_size:
            raise ValueError('The reference must return one lazy handle per model data rank.')
        local_count = len(inputs) // data_world_size
        split_handles = []
        for rank, handle in enumerate(outputs):
            start = rank * local_count
            end = start + local_count
            split_handles.extend(handle.split(_precollated_slices(inputs[start:end], counts[start:end])))
        return split_handles
    split = getattr(outputs, 'split', None)
    if callable(split):
        return split(parts)
    return [outputs[part] for part in parts]


def reference_logps_for(reference, inputs, *, policy, micro_batch_size=None, shard=False):
    """Run a reference model and normalize its logps to the inputs' precollated boundaries."""
    if reference is None:
        return None
    use_shards = False
    if reference is policy:
        outputs = reference.forward_only(
            inputs=_copy_forward_inputs(inputs),
            disable_lora=True,
            compute_loss=False,
            micro_batch_size=micro_batch_size,
        )
        logps = outputs.get('logps')
    else:
        use_shards = shard and _same_device_mesh(policy.device_mesh, reference.device_mesh)
        forward = reference.forward_only_logps if use_shards else reference.forward_only
        outputs = forward(inputs=inputs, compute_loss=False, micro_batch_size=micro_batch_size)
        if use_shards:
            uncollected = getattr(outputs, 'uncollected', None)
            logps = uncollected() if callable(uncollected) else outputs
        else:
            logps = outputs.get('logps')
    return _split_reference_output(logps, inputs=inputs, policy=policy, use_shards=use_shards)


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


def compute_reference_logps(model, inputs, **kwargs):
    """Run the adapter-disabled reference forward used by shared-reference DPO."""
    outputs = model.forward_only(
        inputs=_copy_forward_inputs(inputs),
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
                         f'but precollated sample_count totals {sum(counts)}')
    outputs = []
    offset = 0
    for count in counts:
        outputs.append(rows[offset:offset + count])
        offset += count
    return outputs


def merge_reference_logps(model, inputs, kwargs, **forward_kwargs):
    """Move a requested shared-reference forward into the current actor call."""
    requested = kwargs.pop('compute_reference', False)
    if requested:
        ref_logps = compute_reference_logps(model, inputs, **forward_kwargs)
        if ref_logps is not None:
            kwargs['ref_logps'] = ref_logps


def resolve_reference_merge(model, inputs, kwargs, *, forward_only, **forward_kwargs):
    """Use one training schedule for shared reference when pipeline parallelism is disabled."""
    requested = kwargs.get('compute_reference', False)
    single_schedule = requested and not forward_only and (model.device_mesh.pp_world_size or 1) == 1
    if requested and not single_schedule:
        merge_reference_logps(model, inputs, kwargs, **forward_kwargs)
    else:
        kwargs.pop('compute_reference', None)
    return single_schedule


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


def merge_actor_reference(model, inputs, kwargs, *, adapter_name=None, loss_key=None):
    """Merge shared-reference computation into a model's current forward call."""
    adapter_name = adapter_name or kwargs.get('adapter_name', model._get_default_group())
    loss_key = loss_key if loss_key is not None else kwargs.get('loss_key')
    merge_reference_logps(
        model, inputs, kwargs, adapter_name=adapter_name, task=kwargs.get('task', 'causal_lm'), loss_key=loss_key)


def restore_cached_reference_logps(status, kwargs, *, is_training):
    """Reuse reference logps computed during a separate forward-only eval call."""

    stored = (status.forward_kwargs or {}).get('ref_logps') if not is_training \
        and kwargs.get('ref_logps') is None else None
    if stored is not None:
        kwargs['ref_logps'] = stored


def can_use_native_loss(forward_only, compute_loss, return_logits, task, labels, temperature, output_fields,
                        unwrapped_model):
    """Whether mcore can return per-token CE directly for a reference-only probe."""
    return (forward_only and not compute_loss and not return_logits and task == 'causal_lm' and labels is not None
            and temperature == 1.0 and 'entropies' not in output_fields
            and not getattr(unwrapped_model.config, 'mtp_num_layers', 0))


def append_reference_logps(logps_list,
                           model,
                           unwrapped_model,
                           model_kwargs,
                           *,
                           labels,
                           batch,
                           processor,
                           temperature=1.0):
    logps_list.append(
        run_reference_forward(
            model,
            unwrapped_model,
            model_kwargs,
            labels=labels,
            batch=batch,
            processor=processor,
            temperature=temperature))


def run_reference_forward(model, unwrapped_model, model_kwargs, *, labels, batch, processor, temperature=1.0):
    """Run the adapter-disabled reference inside an existing causal-LM mcore forward step."""
    if labels is None:
        raise ValueError('shared-reference forward requires token-level labels')
    adapter_context = (
        unwrapped_model.disable_adapter() if isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
    with torch.no_grad(), _eval_scope(model), adapter_context:
        output_tensor = model(**_copy_forward_inputs(model_kwargs))
    return reference_logps_from_output(output_tensor, labels, batch, processor, temperature)

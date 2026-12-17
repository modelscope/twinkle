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

    def _compute_reference_logps(self, inputs, **kwargs):
        outputs = self.forward_only(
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
            raise ValueError(f'{self.__class__.__name__} returned {len(rows)} reference rows, '
                             f'but precollated sample_count totals {sum(counts)}')
        outputs = []
        offset = 0
        for count in counts:
            outputs.append(rows[offset:offset + count])
            offset += count
        return outputs

    def _merge_reference_logps(self, inputs, kwargs, **forward_kwargs):
        if kwargs.pop('compute_reference', False):
            ref_logps = self._compute_reference_logps(inputs, **forward_kwargs)
            if ref_logps is not None:
                kwargs['ref_logps'] = ref_logps

    def _merge_actor_reference(self, inputs, kwargs, *, adapter_name=None, loss_key=None):
        adapter_name = adapter_name or kwargs.get('adapter_name', self._get_default_group())
        loss_key = loss_key if loss_key is not None else kwargs.get('loss_key')
        self._merge_reference_logps(
            inputs, kwargs, adapter_name=adapter_name, task=kwargs.get('task', 'causal_lm'), loss_key=loss_key)

    def _resolve_reference_merge(self, inputs, kwargs, *, forward_only, **forward_kwargs):
        requested = kwargs.get('compute_reference', False)
        single_schedule = requested and not forward_only and (self.device_mesh.pp_world_size or 1) == 1
        if requested and not single_schedule:
            self._merge_reference_logps(inputs, kwargs, **forward_kwargs)
        else:
            kwargs.pop('compute_reference', None)
        return single_schedule

    @staticmethod
    def _restore_cached_reference_logps(status, kwargs, *, is_training):
        stored = (status.forward_kwargs or {}).get('ref_logps') if not is_training \
            and kwargs.get('ref_logps') is None else None
        if stored is not None:
            kwargs['ref_logps'] = stored

    @staticmethod
    def _can_use_native_loss(forward_only, compute_loss, return_logits, task, labels, temperature, output_fields,
                             unwrapped_model):
        return (forward_only and not compute_loss and not return_logits and task == 'causal_lm' and labels is not None
                and temperature == 1.0 and 'entropies' not in output_fields
                and not getattr(unwrapped_model.config, 'mtp_num_layers', 0))

    @staticmethod
    def _token_logps_from_logits(output_tensor, labels, temperature=1.0, *, return_entropy=False):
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

    @classmethod
    def _reference_logps_from_output(cls, output_tensor, labels, batch, processor, temperature=1.0):
        logps, _ = cls._token_logps_from_logits(output_tensor, labels, temperature)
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

    def _run_reference_forward(self, unwrapped_model, model_kwargs, *, labels, batch, processor, temperature=1.0):
        if labels is None:
            raise ValueError('shared-reference forward requires token-level labels')
        adapter_context = (
            unwrapped_model.disable_adapter() if isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
        with torch.no_grad(), _eval_scope(self), adapter_context:
            output_tensor = self(**_copy_forward_inputs(model_kwargs))
        return self._reference_logps_from_output(output_tensor, labels, batch, processor, temperature)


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


@contextmanager
def _eval_scope(model):
    modules = {module: module.training for module in model.modules()}
    try:
        model.eval()
        yield
    finally:
        for module, training in modules.items():
            module.training = training

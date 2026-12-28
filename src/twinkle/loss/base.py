# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle.data_format import InputFeature, LossOutput, ModelOutput


class Loss:

    require_logits = False
    #: True when the objective normalizes over the whole vocabulary rather than a TP shard.
    requires_full_vocab_logits = False
    require_entropy = False
    require_logps = True
    require_values = False
    #: True when the loss consumes last hidden states + the lm_head module instead of materialised
    #: logits; it MUST fall back to materialised logits when ``outputs`` carries no ``lm_head``.
    fused_lm_head = False
    #: Mean-reduced sample losses weight micro-batches with ``micro_batch_scale``.
    sample_mean_micro_batches = False
    #: True when the loss is elementwise over token positions and accepts a packed
    #: ``[1, total_tokens]`` batch without unpacking sequences first.
    accepts_packed_sequences = False

    def __call__(self, inputs: InputFeature, outputs: ModelOutput, **kwargs) -> LossOutput:
        ...

    def validate_inputs(self, inputs, **kwargs) -> None:
        """Reject a batch before any rank starts its forward pass.

        Loss implementations whose alignment rules can fail per sample override
        this hook. The default accepts every batch.
        """
        return None

    @staticmethod
    def _transport_device(*values):
        """Find the accelerator device of the tensors a loss call works on."""
        import torch

        fallback = None
        for value in values:
            found = None
            if isinstance(value, torch.Tensor):
                if value.device.type != 'cpu':
                    return value.device
                fallback = fallback or value.device
            elif isinstance(value, dict):
                found = Loss._transport_device(*value.values())
            elif isinstance(value, (list, tuple)):
                found = Loss._transport_device(*value)
            if found is not None and found.type != 'cpu':
                return found
            fallback = fallback or found
        return fallback

    @staticmethod
    def _collect_transport_refs(value, refs):
        from twinkle.utils.ipc import CudaIpcRef

        if isinstance(value, CudaIpcRef):
            refs.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                Loss._collect_transport_refs(item, refs)
        elif isinstance(value, (list, tuple)):
            for item in value:
                Loss._collect_transport_refs(item, refs)
        return refs

    @classmethod
    def _release_transport_refs(cls, refs):
        if not refs:
            return
        from twinkle.utils.ipc import release_cuda_ipc_refs

        release_cuda_ipc_refs(refs)

    @classmethod
    def _materialize_transport_value(cls, value, *, device=None, dtype=None, move_tensors: bool = True):
        import numpy as np
        import torch

        from twinkle.utils.ipc import CudaIpcRef

        if isinstance(value, CudaIpcRef):
            tensor = value.rebuild()
            if device is not None and tensor.device != device:
                tensor = tensor.to(device)
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            return tensor
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in 'biufc':
                return value
            try:
                tensor = torch.from_numpy(value)
            except (TypeError, ValueError):
                return value
            if move_tensors and device is not None and tensor.device != device:
                if device.type != 'cpu' and tensor.device.type == 'cpu':
                    staged = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
                    staged.copy_(tensor)
                    tensor = staged
                tensor = tensor.to(device)
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            return tensor
        if isinstance(value, torch.Tensor):
            if not move_tensors:
                return value
            if device is not None and value.device != device:
                if value.device.type == 'cpu' and device.type != 'cpu' and not value.requires_grad:
                    staged = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                    staged.copy_(value)
                    value = staged
                value = value.to(device)
            if dtype is not None and value.dtype != dtype:
                value = value.to(dtype=dtype)
            return value
        if isinstance(value, list):
            return [
                cls._materialize_transport_value(item, device=device, dtype=dtype, move_tensors=move_tensors)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                cls._materialize_transport_value(item, device=device, dtype=dtype, move_tensors=move_tensors)
                for item in value)
        if isinstance(value, dict):
            return {
                key: cls._materialize_transport_value(item, device=device, dtype=dtype, move_tensors=move_tensors)
                for key, item in value.items()
            }
        return value

    @classmethod
    def materialize_transport(cls, value, *, device=None, dtype=None, move_tensors: bool = True):
        """Turn response-row transport payloads (IPC refs, numpy rows, CPU rows) into tensors.

        ``prepare_kwargs`` uses this before every loss call so individual losses receive ordinary
        tensors; losses that accept raw rows directly may also call it on their arguments.
        """
        refs = cls._collect_transport_refs(value, [])
        try:
            return cls._materialize_transport_value(value, device=device, dtype=dtype, move_tensors=move_tensors)
        finally:
            cls._release_transport_refs(refs)

    def prepare_kwargs(self, inputs, outputs, kwargs):
        """Materialize transported loss kwargs once, before loss dispatch."""
        if not kwargs:
            return kwargs
        refs = []
        for value in kwargs.values():
            self._collect_transport_refs(value, refs)
        device = self._transport_device(outputs)
        if device is None:
            device = self._transport_device(inputs)
        try:
            return {
                key: self._materialize_transport_value(value, device=device, move_tensors=False)
                for key, value in kwargs.items()
            }
        finally:
            self._release_transport_refs(refs)

    def micro_batch_scale(self, inputs: list[InputFeature], indices: list[int]) -> float:
        if len(indices) == len(inputs):
            return 1.0
        raise NotImplementedError(
            f'{self.__class__.__name__} does not support micro-batching, including dynamic batching')

    def sample_mean_micro_batch_scale(self,
                                      inputs: list[InputFeature],
                                      indices: list[int],
                                      *,
                                      batch_size: int | None = None) -> float:
        """Sample-weighted micro-batch fraction, using precollated package counts when present."""
        from twinkle.processor.precollate import precollated_sample_counts
        counts = precollated_sample_counts(inputs)
        if counts is not None:
            return sum(counts[index] for index in indices) / sum(counts)
        total = len(inputs) if batch_size is None else batch_size
        return len(indices) / total

    def micro_batch_kwargs(self, kwargs, indices, batch_size):
        """Keep sample-aligned loss inputs in the same order as the selected model inputs."""
        from twinkle.model.micro_batch import select_batch

        return {key: select_batch(value, indices, batch_size) for key, value in kwargs.items()}

    def batch_normalizer(self, inputs: list[InputFeature]):
        """Return this batch's additive reduction denominator, or ``None`` for mean-reduced losses."""
        return None

# Copyright (c) ModelScope Contributors. All rights reserved.

import torch
from torch import nn


class HostEmbedding(nn.Module):
    """Keep a frozen table on CPU while returning lookups to the input device.

    The table is deliberately not a child parameter or buffer: FSDP must not
    broadcast or all-gather it onto the accelerator. Full checkpoint collection
    includes it explicitly; adapter checkpoints retain the base checkpoint reference.
    Gathering into a pinned staging buffer lets the device copy run asynchronously.
    """

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        if embedding.weight.requires_grad or embedding.weight.is_meta:
            raise ValueError('HostEmbedding requires a materialized, frozen embedding table.')
        embedding.to(device='cpu')
        object.__setattr__(self, '_embedding', embedding)
        object.__setattr__(self, '_staging', None)

    @property
    def weight(self):
        return self._embedding.weight

    def _staging_buffer(self, n: int, use_event: bool):
        table = self._embedding.weight
        buffer, event = self._staging or (None, None)
        if buffer is None or buffer.shape[0] < n:
            if event is not None:
                event.synchronize()  # an in-flight copy may still be reading the old buffer
            # Later training steps also write into buffers allocated during inference.
            with torch.inference_mode(False):
                buffer = torch.empty(n, table.shape[-1], dtype=table.dtype, pin_memory=torch.cuda.is_available())
            event = torch.cuda.Event() if use_event and buffer.is_pinned() else None
            object.__setattr__(self, '_staging', (buffer, event))
        return buffer[:n], event

    def forward(self, input_ids):
        table = self._embedding.weight
        # A table that was moved off the host (or CPU ids) needs no staging: look it up directly.
        if table.device.type != 'cpu':
            return self._embedding(input_ids.to(table.device)).to(input_ids.device)
        if input_ids.device.type == 'cpu':
            return self._embedding(input_ids)
        ids = input_ids.detach().to('cpu', copy=False)
        # `torch.cuda.Event` only orders streams on CUDA devices.
        buffer, event = self._staging_buffer(ids.numel(), use_event=input_ids.device.type == 'cuda')
        if event is not None:
            event.synchronize()  # the previous asynchronous copy must land before refilling
        torch.index_select(table, 0, ids.reshape(-1).long(), out=buffer)
        rows = buffer.to(input_ids.device, non_blocking=event is not None)
        if event is not None:
            event.record()
        return rows.view(*input_ids.shape, table.shape[-1])

    @staticmethod
    def load_host_state(model, state_dict):
        """Restore host tables locally and exclude them from device state-dict broadcasts."""
        remaining = dict(state_dict)
        for name, module in model.named_modules():
            if isinstance(module, HostEmbedding):
                key = f'{name}.weight' if name else 'weight'
                if key not in remaining:
                    raise ValueError(f'Full checkpoint is missing host embedding {key!r}.')
                module.load_state_dict({'weight': remaining.pop(key)})
        return remaining

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + 'weight'
        if key in state_dict:
            weight = state_dict.pop(key)
            if weight.shape != self.weight.shape or weight.dtype != self.weight.dtype:
                error_msgs.append(f'{key}: host embedding checkpoint shape or dtype does not match.')
            else:
                # Rebind immutable CPU storage rather than copying a huge table into each rank's old mapping.
                self._embedding.weight = nn.Parameter(weight.detach().to('cpu'), requires_grad=False)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-side glue for fused log-probabilities (transformers and megatron backends)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Optional

import torch

from twinkle.kernel.ops.fused_linear_selective_log_softmax import chunked_fused_linear_selective_log_softmax


@contextlib.contextmanager
def readable_param(param: Optional[torch.Tensor]):
    """Yield ``param`` fully readable under DTensor/ZeRO-3 sharding."""
    if param is None:
        yield None
        return
    if hasattr(param, 'full_tensor'):
        yield param.full_tensor()
    elif hasattr(param, 'ds_id'):
        if getattr(param, 'requires_grad', False):
            raise ValueError('fused log probabilities do not support a trainable ZeRO-3 output projection')
        from deepspeed.runtime.zero import GatheredParameters
        with GatheredParameters([param]):
            # Keep an independent view of the gathered storage: the context restores the empty
            # ZeRO-3 shard on exit, while backward still needs the full weight.
            yield param.detach()
    else:
        yield param


def fused_log_probs_from_head(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    head: Any,
    *,
    temperature: float = 1.0,
    return_entropy: bool = False,
    chunk_rows: Optional[int] = None,
    tp_group=None,
    vocab_size: Optional[int] = None,
):
    """Compute per-token logps (and optionally entropy) from hidden states + an ``lm_head``-like module."""
    if labels is None:
        raise ValueError('fused log probabilities require labels')
    if hidden.shape[:-1] != labels.shape:
        raise ValueError(f'hidden states {tuple(hidden.shape)} do not match labels {tuple(labels.shape)}')
    masked_labels = labels.masked_fill(labels == -100, 0)
    weight = getattr(head, 'weight', None)
    if weight is None:
        raise ValueError(f'{type(head).__name__} has no weight for fused log-probability computation')
    bias = getattr(head, 'bias', None)
    with contextlib.ExitStack() as stack:
        weight = stack.enter_context(readable_param(weight))
        bias = stack.enter_context(readable_param(bias))
        return chunked_fused_linear_selective_log_softmax(
            hidden,
            weight,
            masked_labels,
            temperature,
            return_entropy,
            bias=bias,
            chunk_rows=chunk_rows,
            tp_group=tp_group,
            vocab_size=vocab_size,
        )


@dataclass
class LMHeadContext:
    """Captures the output layer of one megatron micro-batch from the ``output_processor`` hook."""

    output_layer: Any = None
    output_weight: Optional[torch.Tensor] = None

    def weight(self):
        if self.output_weight is not None:
            return self.output_weight
        if self.output_layer is None:
            raise RuntimeError('output_processor was not invoked during the model forward')
        return self.output_layer.weight

    def bias(self):
        if self.output_layer is None:
            raise RuntimeError('output_processor was not invoked during the model forward')
        return getattr(self.output_layer, 'bias', None)


def hidden_states_output_processor(*,
                                   hidden_states: torch.Tensor,
                                   output_layer: Any,
                                   output_weight: Optional[torch.Tensor] = None,
                                   context: LMHeadContext,
                                   **kwargs) -> torch.Tensor:
    """mcore-bridge ``output_processor`` hook: return hidden states ``[b, s, h]`` instead of logits."""
    if kwargs.get('labels') is not None:
        raise ValueError('fused log probabilities hook must run with labels=None (labels are consumed by twinkle)')
    context.output_layer = output_layer
    context.output_weight = output_weight
    # mcore hidden_states is [s, b, h]; output_tensor from GPTModel.forward is [b, s, h].
    return hidden_states.transpose(0, 1).contiguous()

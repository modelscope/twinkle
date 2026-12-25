# Copyright (c) ModelScope Contributors. All rights reserved.
"""Defer the lm_head matmul to a fused-linear-CE / RL log-probability loss.

Under accelerate-FSDP2, callers must issue a one-time ``dist.barrier()`` + device synchronize
before the first fused-CE training step, or the lazy ``fully_shard`` init collectives can race
with the loss's ``lm_head.weight`` gather and deadlock the first backward.
"""
from types import MethodType
from typing import TYPE_CHECKING, Optional

from twinkle.patch import Patch

if TYPE_CHECKING:
    import torch

# Reuse the lm-head discovery list from the embedding patch verbatim — same
# families (Qwen / Llama / Phi3 with 'lm_head', GPT-NeoX with 'embed_out', ...).
from twinkle.patch.transformers_emb import get_lm_head_model

_LM_HEADS = ['lm_head', 'embed_out', 'output_layer', 'output']


def _identity_forward(self, hidden_states):
    """Return hidden states unchanged; the vocab GEMM is deferred to the loss."""
    return hidden_states


class TransformersFusedCEPatch(Patch):
    """Skip the lm_head matmul so a fused-linear-CE loss can take over. Reversible; device-agnostic."""

    def __call__(self, module, *args, **kwargs):
        from torch.nn import Module
        lm_head_model = get_lm_head_model(module, lm_heads=_LM_HEADS)

        head: Optional[Module] = None
        for name in _LM_HEADS:
            if hasattr(lm_head_model, name):
                head = getattr(lm_head_model, name)
                break
        assert head is not None, 'Cannot find the proper lm_head name'

        # A weight-only projection would bypass a custom head, including one inside a wrapper.
        # Leave logits intact so the loss uses its ordinary materialized-logits path.
        for layer in head.modules():
            attrs = vars(layer)
            if attrs.get('_twinkle_kernel_class_replaced') or 'forward' in attrs.get('_twinkle_kernel_methods', {}):
                return module

        # Save originals BEFORE mutation so unpatch can restore them verbatim.
        self._head = head
        self._origin_forward = head.forward
        head.forward = MethodType(_identity_forward, head)

        # Closure captures `head` so the hook can stash the module reference
        # without polluting the lm_head_model with attributes.
        def _stash_lm_head_hook(module, args, kwargs, output):
            # Preserve the full HF ModelOutput; only add the lm_head reference.
            # output.logits is hidden_states here (identity forward).
            if hasattr(output, 'items'):
                out = dict(output.items())
            elif isinstance(output, dict):
                out = dict(output)
            elif isinstance(output, (tuple, list)):
                # HF non-return_dict path: (logits, ...) — keep logits only.
                out = {'logits': output[0] if len(output) else None}
            else:
                out = {'logits': output}
            out['lm_head'] = head
            return out

        self._hook_handle = lm_head_model.register_forward_hook(_stash_lm_head_hook, with_kwargs=True)
        return module

    def unpatch(self, module, *args, **kwargs):
        handle = getattr(self, '_hook_handle', None)
        if handle is not None:
            handle.remove()
            self._hook_handle = None

        head = getattr(self, '_head', None)
        origin = getattr(self, '_origin_forward', None)
        if head is not None and origin is not None:
            head.forward = origin
            self._origin_forward = None
            self._head = None
        return module

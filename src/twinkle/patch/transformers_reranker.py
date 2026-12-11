# Copyright (c) ModelScope Contributors. All rights reserved.
from types import MethodType
from typing import TYPE_CHECKING, Optional

from twinkle.patch import Patch
from twinkle.patch.transformers_emb import _LM_HEADS, get_lm_head_model

_MARKER = '_twinkle_reranker_head'

if TYPE_CHECKING:
    import torch


class TransformersGenerativeRerankerPatch(Patch):
    """Wrap ``lm_head`` so it emits a per-token relevance score ``[B, T, 1]``. Reversible via ``unpatch``.

    ``positive_token_id`` / ``negative_token_id`` are resolved by the caller (from the template
    tokenizer) and passed in, so the patch itself needs no tokenizer and stays device/model agnostic.
    """

    def __init__(self, positive_token_id: int, negative_token_id: int):
        self.positive_token_id = positive_token_id
        self.negative_token_id = negative_token_id

    def __call__(self, module, *args, **kwargs):
        from torch.nn import Module
        lm_head_model = get_lm_head_model(module, lm_heads=_LM_HEADS)

        head: Optional[Module] = None
        for name in _LM_HEADS:
            if hasattr(lm_head_model, name):
                head = getattr(lm_head_model, name)
                break
        assert head is not None, 'Cannot find the proper lm_head name'
        # Idempotent: a second apply must not wrap the first wrapper (unpatch only restores one layer).
        if getattr(head.forward, _MARKER, False):
            self._head = head
            self._origin_forward = getattr(head.forward, '_origin_forward', head.forward)
            return module

        # Save originals BEFORE mutation so unpatch can restore them verbatim.
        self._head = head
        self._origin_forward = head.forward

        pos_id, neg_id = self.positive_token_id, self.negative_token_id

        def _reranker_head_forward(self, hidden_states: 'torch.Tensor') -> 'torch.Tensor':
            import torch.nn.functional as F

            # Only the two rows we need: score = logit(pos) - logit(neg), computed per token.
            weight = self.weight[[pos_id, neg_id]]
            logits = F.linear(hidden_states, weight)
            return logits[..., 0:1] - logits[..., 1:2]

        # Marker/origin must ride on the function, not the bound method: MethodType has no __dict__;
        # bound-method attribute reads forward to __func__, so the idempotency probe still resolves.
        setattr(_reranker_head_forward, _MARKER, True)
        _reranker_head_forward._origin_forward = self._origin_forward
        head.forward = MethodType(_reranker_head_forward, head)
        return module

    def unpatch(self, module, *args, **kwargs):
        head = getattr(self, '_head', None)
        origin = getattr(self, '_origin_forward', None)
        if head is not None and origin is not None:
            head.forward = origin
            self._origin_forward = None
            self._head = None
        return module

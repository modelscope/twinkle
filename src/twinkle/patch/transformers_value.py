# Copyright (c) ModelScope Contributors. All rights reserved.
from types import MethodType
from typing import TYPE_CHECKING

from twinkle.patch import Patch

if TYPE_CHECKING:
    import torch

#: Submodule names HF uses for seq_cls / reward / value heads: ``score``/``classifier`` for
#: AutoModelForSequenceClassification, ``v_head``/``value_head`` for reward models.
_SCORE_NAMES = ('score', 'classifier', 'v_head', 'value_head')


class TransformersValuePatch(Patch):
    """Return the seq_cls head's per-token scores as logits (skip HF's internal pooling). Reversible.

    Args:
        squeeze_single: If True (default, PPO value), squeeze ``[B, T, 1]`` to ``[B, T]``.
            If False (seq_cls/reranker), keep 3D so ``_pool_last_valid_token`` einsum works.
    """

    def __init__(self, squeeze_single: bool = True):
        self._squeeze_single = squeeze_single

    def __call__(self, module, *args, **kwargs):
        score = self._find_score(module)
        # Save originals BEFORE mutation so unpatch restores them verbatim.
        self._score = score
        self._origin_forward = score.forward
        captured: dict = {}
        origin = self._origin_forward

        def _score_capture(self, hidden_states: 'torch.Tensor') -> 'torch.Tensor':
            out = origin(hidden_states)  # [B, T, num_labels], the per-token head output
            captured['per_token'] = out
            return out

        score.forward = MethodType(_score_capture, score)
        self._captured = captured
        # Surface the per-token scores before FSDP's post-forward hook registers the
        # backward unshard hook; replacing its output afterwards bypasses that hook.
        self._hook = module.register_forward_hook(self._surface, with_kwargs=True, prepend=True)
        return module

    def _surface(self, module, args, kwargs, output):
        per_token = self._captured.get('per_token')
        if per_token is None:
            return output
        if self._squeeze_single and per_token.dim() == 3 and per_token.shape[-1] == 1:
            per_token = per_token[..., 0]
        return {'logits': per_token}

    @staticmethod
    def _find_score(module):
        from peft import PeftModel
        base = module.model if isinstance(module, PeftModel) else module
        for name in _SCORE_NAMES:
            head = getattr(base, name, None)
            if head is not None:
                return head
        raise AssertionError('seq_cls score/classifier head not found on the model; '
                             "build with task_type='seq_cls' or task_type='reranker'.")

    def unpatch(self, module, *args, **kwargs):
        hook = getattr(self, '_hook', None)
        if hook is not None:
            hook.remove()
            self._hook = None
        score = getattr(self, '_score', None)
        origin = getattr(self, '_origin_forward', None)
        if score is not None and origin is not None:
            score.forward = origin
            self._origin_forward = None
            self._score = None
        return module

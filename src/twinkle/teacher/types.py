# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any


class TeacherScores(dict):
    """One routed teacher batch in the frame consumed by GKD or advantage estimation."""

    def __init__(
        self,
        *,
        logits: Any = None,
        topk_indices: Any = None,
        topk_logprobs: Any = None,
        logps: Any = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            key: value
            for key, value in {
                'logits': logits,
                'topk_indices': topk_indices,
                'topk_logprobs': topk_logprobs,
                'logps': logps,
            }.items() if value is not None
        }
        payload['metrics'] = {} if metrics is None else metrics
        super().__init__(payload)

    def __getattr__(self, name: str) -> Any:
        if name in {'logits', 'topk_indices', 'topk_logprobs', 'logps'}:
            return self.get(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def get(self, key: str, default: Any = None) -> Any:
        if key == 'field_frames':
            frames = {}
            if self.logps is not None:
                frames['logps'] = 'response'
            if self.logits is not None:
                frames['logits'] = 'response'
            return frames or default
        return super().get(key, default)

    def gkd_kwargs(self, *, topk: int | None, apply_sft_loss: bool) -> dict[str, Any]:
        if self.logits is not None:
            return {'teacher_logits': self.logits, 'topk': topk, 'apply_sft_loss': apply_sft_loss}
        if self.topk_logprobs is not None and self.topk_indices is not None:
            return {
                'teacher_topk_logprobs': self.topk_logprobs,
                'teacher_topk_indices': self.topk_indices,
                'topk': topk,
                'apply_sft_loss': apply_sft_loss,
            }
        raise ValueError('TeacherScores carries no GKD teacher distribution.')

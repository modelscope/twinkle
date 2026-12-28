# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import Any

from twinkle.data_format import SamplingParams
from twinkle.utils import collect
from .alignment import model_scores, sampler_scores, verify_response_alignment, verify_tokenizer
from .types import TeacherScores


class TeacherScorer:
    """One frozen teacher's backend-specific scoring implementation."""

    def score_gkd(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                  topk: int | None) -> TeacherScores:
        raise NotImplementedError

    def score_logps(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                    temperature: float) -> TeacherScores:
        raise NotImplementedError


class ModelTeacherScorer(TeacherScorer):

    def __init__(
        self,
        model: Any,
        *,
        micro_batch_size: int,
        disable_lora: bool = False,
        offload: bool = False,
        owns_model: bool = True,
        vocab_size: int | None = None,
        logits_ipc: bool = False,
    ) -> None:
        if micro_batch_size < 1:
            raise ValueError('teacher micro_batch_size must be positive.')
        self.model = model
        self.micro_batch_size = micro_batch_size
        self.disable_lora = disable_lora
        self.offload = offload
        self.owns_model = owns_model
        self.vocab_size = vocab_size
        self.logits_ipc = logits_ipc

    def close(self) -> None:
        if self.owns_model:
            close = getattr(self.model, 'close', None)
            if callable(close):
                close()

    def _forward(
        self,
        inputs: Sequence[dict[str, Any]],
        *,
        output_fields: Sequence[str],
        return_logits: bool = False,
        temperature: float | None = None,
        stash_logits: bool = False,
    ) -> Any:
        if self.offload:
            self.model.reload_to_gpu()
        try:
            kwargs: dict[str, Any] = {
                'inputs': list(inputs),
                'output_frame': 'response',
                'output_fields': tuple(output_fields),
                'compute_loss': False,
                'micro_batch_size': self.micro_batch_size,
            }
            if return_logits:
                kwargs['return_logits'] = True
            if stash_logits:
                # A full-vocab response logits row is huge; lift it to a worker-side object
                # reference so the teacher actor and later RPCs forward the reference only.
                kwargs['_stash_fields'] = ('logits', )
                if self.logits_ipc:
                    # Teacher and student ranks share physical GPUs: publish the rows as CUDA IPC
                    # handles instead of copying full-vocab logits through host memory.
                    kwargs['_keep_logits_on_device'] = True
            if temperature is not None:
                kwargs['temperature'] = temperature
            if self.disable_lora:
                kwargs['disable_lora'] = True
            outputs = self.model.forward_only(**kwargs)
            if stash_logits:
                if hasattr(outputs, 'result'):
                    outputs = outputs.result()
                elif type(outputs).__module__ == 'ray' and type(outputs).__name__ == 'ObjectRef':
                    import ray
                    outputs = ray.get(outputs)
            else:
                outputs = collect(outputs)
            if return_logits:
                # Full-vocab response logits leave a large cached block and the eval status tensor
                # on the teacher actor; release both before the trainer restores activation memory.
                release = getattr(self.model, 'release_eval_cache', None)
                if callable(release):
                    collect(release())
            return outputs
        finally:
            if self.offload:
                self.model.offload_to_cpu()

    @staticmethod
    def _topk(logits: Any, width: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        indices, logprobs = [], []
        for row in logits:
            values = torch.as_tensor(row).float()
            row_logps = torch.log_softmax(values, dim=-1)
            row_logps, row_indices = row_logps.topk(width, dim=-1)
            indices.append(row_indices)
            logprobs.append(row_logps)
        return indices, logprobs

    def score_gkd(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                  topk: int | None) -> TeacherScores:
        outputs = self._forward(inputs, output_fields=('logits', ), return_logits=True, stash_logits=topk is None)
        logits = model_scores(outputs, student_features, inputs)
        if topk is None:
            return TeacherScores(logits=logits)
        if self.vocab_size is not None and topk > self.vocab_size:
            raise ValueError(f'gkd_logits_topk={topk} exceeds the student vocab size {self.vocab_size}.')
        indices, logprobs = self._topk(logits, topk)
        if self.vocab_size is not None:
            for row in indices:
                if bool((row < 0).any() or (row >= self.vocab_size).any()):
                    raise ValueError(
                        f'model teacher returned token ids outside the student vocab [0, {self.vocab_size}).')
        return TeacherScores(topk_indices=indices, topk_logprobs=logprobs)

    def score_logps(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                    temperature: float) -> TeacherScores:
        if temperature <= 0:
            raise ValueError('teacher temperature must be positive.')
        outputs = self._forward(inputs, output_fields=('logps', ), temperature=temperature)
        verify_response_alignment(student_features, inputs)
        verify_tokenizer(outputs, student_features)
        frames = outputs.get('field_frames') or {}
        rows = outputs.get('logps')
        if frames.get('logps') != 'response' or rows is None or len(rows) != len(inputs):
            raise ValueError('model teacher returned an incomplete response-framed logps lane.')
        logps = [[float(value) for value in row] for row in rows]
        return TeacherScores(logps=logps)


class SamplerTeacherScorer(TeacherScorer):

    def __init__(
        self,
        sampler: Any,
        *,
        use_base_model: bool = False,
        adapter_path: str | None = None,
        owns_sampler: bool = True,
        max_model_len: int | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self.sampler = sampler
        self.use_base_model = use_base_model
        self.adapter_path = adapter_path
        self.owns_sampler = owns_sampler
        self.max_model_len = max_model_len
        self.vocab_size = vocab_size

    def close(self) -> None:
        if self.owns_sampler:
            close = getattr(self.sampler, 'close', None)
            if callable(close):
                close()

    def _sample(self, inputs: Sequence[dict[str, Any]], *, topk: int | None) -> list[Any]:
        if self.max_model_len is not None:
            for index, row in enumerate(inputs):
                input_ids = row.get('input_ids')
                if input_ids is None:
                    raise ValueError('sampler teacher scoring requires encoded input_ids.')
                if len(input_ids) + 1 > self.max_model_len:
                    raise ValueError(
                        f'row {index} needs {len(input_ids) + 1} teacher tokens including the scoring token, '
                        f'exceeding max_model_len={self.max_model_len}.')
        # Prompt logprobs are requested at T=1; the shared cluster applies the objective temperature.
        params = SamplingParams(max_tokens=0, prompt_logprobs=topk, temperature=1.0)
        kwargs: dict[str, Any] = {'token_only': True}
        if self.use_base_model:
            kwargs['use_base_model'] = True
        if self.adapter_path is not None:
            kwargs['adapter_path'] = self.adapter_path
        responses = collect(self.sampler.sample(inputs=list(inputs), sampling_params=params, **kwargs))
        if len(responses) != len(inputs):
            raise ValueError('teacher sampler returned a different row count than its request.')
        return list(responses)

    def score_gkd(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                  topk: int | None) -> TeacherScores:
        if topk is None:
            raise ValueError("sampler teacher cannot provide full-vocab logits; use teacher_backend='model'.")
        if self.vocab_size is not None and topk > self.vocab_size:
            raise ValueError(f'gkd_logits_topk={topk} exceeds the student vocab size {self.vocab_size}.')
        responses = self._sample(inputs, topk=topk)
        _, indices, values = sampler_scores(responses, student_features, inputs, topk=topk, vocab_size=self.vocab_size)
        return TeacherScores(topk_indices=indices, topk_logprobs=values)

    def score_logps(self, inputs: Sequence[dict[str, Any]], student_features: Sequence[dict[str, Any]], *,
                    temperature: float) -> TeacherScores:
        if temperature <= 0:
            raise ValueError('teacher temperature must be positive.')
        if temperature != 1.0:
            raise ValueError('sampler prompt logprobs are computed before sampling temperature; sampled-token '
                             'teacher logps at a non-unit temperature require teacher_backend=model.')
        responses = self._sample(inputs, topk=0)
        logps, _, _ = sampler_scores(responses, student_features, inputs, topk=0)
        return TeacherScores(logps=logps)

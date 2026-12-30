# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import Any

from twinkle import remote_class, remote_function
from twinkle.data_format import ground_truth
from twinkle.processor.trajectory import has_privileged_context, response_positions
from twinkle.utils import collect
from .scorer import TeacherScorer
from .types import TeacherScores


def _response_width(row: dict[str, Any]) -> int:
    return len(row.get('response_token_ids') or response_positions(row))


@remote_class(execute='first')
class TeacherCluster:
    """Route each sample to exactly one teacher and restore the original row order."""

    def __init__(
        self,
        scorers: Sequence[TeacherScorer],
        *,
        tags: Sequence[Sequence[str]] | None = None,
        tag_key: str = 'dataset',
        privileged: Any = None,
        temperature: float = 1.0,
        self_teacher: bool = False,
    ) -> None:
        if not scorers:
            raise ValueError('TeacherCluster requires at least one teacher scorer.')
        if temperature <= 0:
            raise ValueError('teacher temperature must be positive.')
        self.scorers = list(scorers)
        self.tag_key = tag_key
        self.privileged = privileged
        self.temperature = temperature
        self.self_teacher = self_teacher
        self.tag_to_teacher: dict[str, int] = {}
        if tags is not None:
            if len(tags) != len(self.scorers):
                raise ValueError('teacher_tags must have one tag list per teacher.')
            if len(self.scorers) == 1:
                raise ValueError('teacher_tags is only valid with multiple teachers.')
            for index, teacher_tags in enumerate(tags):
                if isinstance(teacher_tags, str) or not isinstance(teacher_tags, (list, tuple)) or not teacher_tags:
                    raise ValueError(f'teacher {index} must have a non-empty list of route tags.')
                for tag in teacher_tags:
                    tag = str(tag)
                    if tag in self.tag_to_teacher:
                        raise ValueError(f'teacher tag {tag!r} is assigned more than once.')
                    self.tag_to_teacher[tag] = index

    def _routes(self, inputs: Sequence[dict[str, Any]]) -> list[int]:
        if len(self.scorers) == 1:
            return [0] * len(inputs)
        routes = []
        for row_index, row in enumerate(inputs):
            value = ground_truth(row, self.tag_key)
            if value is None:
                value = row.get(self.tag_key)
            if value is None:
                raise ValueError(f'row {row_index} has no teacher route column {self.tag_key!r}.')
            teacher = self.tag_to_teacher.get(str(value))
            if teacher is None:
                raise ValueError(f'row {row_index} has unknown teacher tag {value!r}.')
            routes.append(teacher)
        return routes

    def _features(self, inputs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.privileged is None:
            return list(inputs)
        if not any(has_privileged_context(row) for row in inputs):
            return list(inputs)
        return list(collect(self.privileged(list(inputs))))

    def _score(self, inputs: Sequence[dict[str, Any]], *, topk: int | None, logps_only: bool) -> TeacherScores:
        if not inputs:
            return TeacherScores(logps=[] if logps_only else None)
        features = self._features(inputs)
        if len(features) != len(inputs):
            raise ValueError('privileged teacher view changed the batch row count.')
        routes = self._routes(inputs)
        results: list[TeacherScores | None] = [None] * len(inputs)
        metrics: dict[str, Any] = {}
        total_tokens = sum(_response_width(row) for row in inputs)
        for teacher_index, scorer in enumerate(self.scorers):
            indices = [index for index, route in enumerate(routes) if route == teacher_index]
            if not indices:
                continue
            teacher_inputs = [features[index] for index in indices]
            student_inputs = [inputs[index] for index in indices]
            result = (
                scorer.score_logps(teacher_inputs, student_inputs, temperature=self.temperature)
                if logps_only else scorer.score_gkd(teacher_inputs, student_inputs, topk=topk))
            for local_index, original_index in enumerate(indices):
                results[original_index] = TeacherScores(
                    logits=None if result.logits is None else result.logits[local_index],
                    topk_indices=None if result.topk_indices is None else result.topk_indices[local_index],
                    topk_logprobs=None if result.topk_logprobs is None else result.topk_logprobs[local_index],
                    logps=None if result.logps is None else result.logps[local_index],
                )
            token_count = sum(_response_width(row) for row in student_inputs)
            prefix = f'teacher_{teacher_index}'
            metrics[f'{prefix}/scored_samples'] = len(indices)
            metrics[f'{prefix}/token_frac'] = token_count / total_tokens if total_tokens else 0.0
            if self.self_teacher and result.logps is not None and all(
                    row.get('old_logps') is not None or row.get('rollout_logps') is not None for row in student_inputs):
                divergences = []
                for row, teacher_logps in zip(student_inputs, result.logps, strict=True):
                    baseline = row.get('old_logps')
                    if baseline is None:
                        baseline = row.get('rollout_logps')
                    old = list(baseline)[:len(teacher_logps)]
                    if len(old) != len(teacher_logps):
                        raise ValueError('policy and teacher logps have different response widths.')
                    divergences.extend(abs(float(a) - float(b)) for a, b in zip(old, teacher_logps, strict=True))
                metrics[f'{prefix}/self_divergence'] = sum(divergences) / len(divergences) if divergences else 0.0
            if result.topk_logprobs is not None:
                metrics[f'{prefix}/topk_truncated'] = 1.0
                masses = []
                for row in result.topk_logprobs:
                    values = torch.exp(torch.as_tensor(row).float())
                    masses.extend(values.sum(dim=-1).reshape(-1).tolist())
                metrics[f'{prefix}/topk_mass'] = sum(masses) / len(masses) if masses else 0.0
        if any(result is None for result in results):
            raise RuntimeError('teacher routing left unscored rows.')
        ordered = [result for result in results if result is not None]
        return TeacherScores(
            logits=[result.logits for result in ordered] if ordered and ordered[0].logits is not None else None,
            topk_indices=[result.topk_indices
                          for result in ordered] if ordered and ordered[0].topk_indices is not None else None,
            topk_logprobs=[result.topk_logprobs
                           for result in ordered] if ordered and ordered[0].topk_logprobs is not None else None,
            logps=[result.logps for result in ordered] if logps_only else None,
            metrics=metrics,
        )

    @remote_function(
        dispatch='all', collect='first', lazy_collect=False, stash=('logits', 'topk_indices', 'topk_logprobs', 'logps'))
    def score_gkd(self, inputs: list[dict[str, Any]], *, topk: int | None = None) -> TeacherScores:
        return self._score(inputs, topk=topk, logps_only=False)

    @remote_function(
        dispatch='all', collect='first', lazy_collect=False, stash=('logits', 'topk_indices', 'topk_logprobs', 'logps'))
    def score_logps(self, inputs: list[dict[str, Any]]) -> TeacherScores:
        return self._score(inputs, topk=None, logps_only=True)

    @remote_function(execute='all', collect='none', lazy_collect=False)
    def close(self) -> None:
        for scorer in self.scorers:
            close = getattr(scorer, 'close', None)
            if close is not None:
                close()

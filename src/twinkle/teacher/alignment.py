# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from collections.abc import Sequence
from typing import Any

from twinkle.processor.trajectory import response_positions


def response_ids(feature: dict[str, Any], positions: Sequence[int]) -> list[int]:
    declared = feature.get('response_token_ids')
    labels = feature.get('labels')
    if isinstance(labels, torch.Tensor):
        labels = labels.tolist()
    labelled = None if labels is None else [int(labels[position]) for position in positions]
    if declared is not None:
        declared = [int(value) for value in declared]
        if labelled is not None and declared != labelled:
            raise ValueError('declared response_token_ids disagree with the encoded response labels.')
        if labels is not None and len(declared) != len(positions):
            raise ValueError('declared response_token_ids have a different width than the response frame.')
        return declared
    if labelled is None:
        raise ValueError('teacher alignment needs response_token_ids or labels.')
    return labelled


def verify_tokenizer(outputs: dict[str, Any], student_features: Sequence[dict[str, Any]]) -> None:
    fingerprint = outputs.get('tokenizer_fingerprint')
    if fingerprint is None:
        return
    for index, feature in enumerate(student_features):
        expected = feature.get('tokenizer_fingerprint')
        if expected is not None and expected != fingerprint:
            raise ValueError(
                f'row {index}: teacher/student tokenizer fingerprints differ: {expected!r} != {fingerprint!r}.')


def verify_response_alignment(student_features: Sequence[dict[str, Any]],
                              teacher_features: Sequence[dict[str, Any]]) -> None:
    if len(student_features) != len(teacher_features):
        raise ValueError('student/teacher feature counts differ.')
    for index, (student, teacher) in enumerate(zip(student_features, teacher_features, strict=True)):
        student_positions = response_positions(student)
        teacher_positions = response_positions(teacher)
        student_ids = response_ids(student, student_positions)
        teacher_ids = response_ids(teacher, teacher_positions)
        if student_ids != teacher_ids:
            raise ValueError(
                f'row {index}: teacher/student response token ids differ; token-in-token-out alignment is required.')


def _topk_rows(entries: Sequence[Any], width: int) -> torch.Tensor:
    ids, logps = [], []
    for entry in entries:
        if entry is None:
            raise ValueError('teacher sampler returned no top-k logprobs for a response token.')
        items = entry.items() if isinstance(entry, dict) else entry
        pairs = [(int(token), float(logp)) for token, logp in items]
        if len(pairs) != width:
            raise ValueError(f'teacher sampler returned {len(pairs)} top-k entries, expected {width}.')
        ids.append([token for token, _ in pairs])
        logps.append([logp for _, logp in pairs])
    return torch.tensor(ids, dtype=torch.long), torch.tensor(logps, dtype=torch.float32)


def sampler_scores(
    responses: Sequence[Any],
    student_features: Sequence[dict[str, Any]],
    teacher_features: Sequence[dict[str, Any]],
    *,
    topk: int,
    vocab_size: int | None = None,
) -> tuple[list[list[float]], list[torch.Tensor], list[torch.Tensor]]:
    """Align vLLM/SGLang prompt logprobs to the student response frame."""
    verify_response_alignment(student_features, teacher_features)
    logps: list[list[float]] = []
    topk_ids: list[torch.Tensor] = []
    topk_logps: list[torch.Tensor] = []
    for response, teacher in zip(responses, teacher_features, strict=True):
        prompt_logps = response.prompt_logprobs
        if prompt_logps is None or len(prompt_logps) != len(teacher.get('input_ids') or []):
            raise ValueError('teacher sampler returned an incomplete prompt_logprobs lane.')
        # The encoded frame is shifted (``encoding.shift``: labels[p] is the token at input
        # position p + 1), so a frame slot's teacher distribution is the engine entry that scores
        # that token, at p + 1; entry p scores the already-consumed token at p.
        slots = [position + 1 for position in response_positions(teacher)]
        if any(slot >= len(prompt_logps) for slot in slots):
            raise ValueError('teacher sampler returned no prompt logprob for the token the response frame predicts.')
        if topk == 0:
            if any(prompt_logps[slot] is None for slot in slots):
                raise ValueError('teacher sampler returned a missing sampled-token logp.')
            logps.append([float(prompt_logps[slot]) for slot in slots])
            continue
        prompt_topk = response.topk_prompt_logprobs
        if prompt_topk is None or len(prompt_topk) != len(prompt_logps):
            raise ValueError('teacher sampler returned an incomplete top-k prompt_logprobs lane.')
        ids, values = _topk_rows([prompt_topk[slot] for slot in slots], topk)
        if vocab_size is not None and bool((ids < 0).any() or (ids >= vocab_size).any()):
            raise ValueError(f'teacher sampler returned token ids outside the student vocab [0, {vocab_size}).')
        topk_ids.append(ids)
        topk_logps.append(values)
    return logps, topk_ids, topk_logps


def model_scores(
    outputs: Any,
    student_features: Sequence[dict[str, Any]],
    teacher_features: Sequence[dict[str, Any]],
) -> Any:
    """Validate a response-framed model forward and return its logits lane."""
    verify_response_alignment(student_features, teacher_features)
    if not isinstance(outputs, dict):
        raise ValueError('model teacher forward must return a mapping.')
    verify_tokenizer(outputs, student_features)
    frames = outputs.get('field_frames') or {}
    if frames.get('logits') != 'response':
        raise ValueError('model teacher logits must be response-framed.')
    rows = outputs.get('logits')
    if rows is None or len(rows) != len(student_features):
        raise ValueError('model teacher returned an incomplete logits lane: '
                         f'rows={None if rows is None else len(rows)}, expected={len(student_features)}, '
                         f"frames={outputs.get('field_frames')!r}.")
    return rows

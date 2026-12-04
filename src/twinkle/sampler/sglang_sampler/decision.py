# Copyright (c) ModelScope Contributors. All rights reserved.
"""The decision (System-1 scoring) request layout SGLang reads, built from a template's ``decision_meta``."""
from __future__ import annotations

from typing import Any, Dict, List

DECISION_META_MISSING = (
    "the encoded record carries no decision_meta: the template did not see the decision columns "
    "(kinds / questions / options), so the engine cannot be told which spans to score.")


def decision_layout(family: str, input_ids: List[int], meta: Dict[str, Any]) -> List[int]:
    """One record's ``decision_meta`` -> SGLang's packed ``decision_layout`` ints.

    ``kev`` scores one decision of ``kind`` at a decide position over a set of option positions;
    ``clef`` scores every question of the record over its own option spans.
    """
    if meta is None:
        raise ValueError(DECISION_META_MISSING)
    if family == 'kev':
        return _kev_layout(input_ids, meta)
    if family == 'clef':
        return _clef_layout(input_ids, meta)
    raise ValueError(f"unknown decision family {family!r}")


def option_counts(family: str, meta: Dict[str, Any]) -> List[int]:
    """How many options each question of the record has; the engine returns that many logits in total."""
    if meta is None:
        raise ValueError(DECISION_META_MISSING)
    if family == 'kev':
        return [len(meta['opt_idx'][0])]
    if family == 'clef':
        return [int(n) for n in (meta.get('n_options') or [])]
    raise ValueError(f"unknown decision family {family!r}")


def _kev_layout(input_ids: List[int], meta: Dict[str, Any]) -> List[int]:
    kind = int(meta['kinds'][0])
    decide = int(meta['decide_idx'][0])
    positions = [int(p) for p in meta['opt_idx'][0]]
    if decide != len(input_ids) - 1 or any(p >= decide for p in positions):
        raise ValueError(
            f"kev decision_meta is inconsistent: decide_idx={decide} for a "
            f"{len(input_ids)}-token prompt with option positions {positions}.")
    layout: List[int] = [len(input_ids), 1, kind, decide, decide + 1, len(positions)]
    for position in positions:
        layout += [position, position + 1]
    return layout


def _clef_layout(input_ids: List[int], meta: Dict[str, Any]) -> List[int]:
    kinds = meta['kinds']
    question_spans = meta['question_spans']
    option_spans = meta['option_spans']
    if not (len(kinds) == len(question_spans) == len(option_spans)):
        raise ValueError(
            f"clef decision_meta disagrees in length: kinds={len(kinds)}, "
            f"question_spans={len(question_spans)}, option_spans={len(option_spans)}.")
    layout: List[int] = [len(input_ids), len(kinds)]
    for kind, (start, end), spans in zip(kinds, question_spans, option_spans):
        layout += [int(kind), int(start), int(end), len(spans)]
        for option_start, option_end in spans:
            layout += [int(option_start), int(option_end)]
    return layout

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Any

from twinkle.data_format.sampling import VLLM_DECISION_FAMILIES

DECISION_META_MISSING = ('the encoded record carries no decision_meta: the template did not see the decision '
                         'columns (kinds / questions / options), so the engine cannot be told which spans to score.')


def decision_n_options(meta: dict[str, Any]) -> list[int]:
    """How many options each question of the record has; the engine returns that many logits."""
    return [int(n) for n in (meta.get('n_options') or [])]


def joint_schema(meta: dict[str, Any], prompt_len: int) -> dict[str, Any]:
    """One record's ``decision_meta`` -> the ``joint_schema`` dict vLLM's joint-schema pooler reads
    from ``PoolingParams.extra_kwargs``.

    The pooler restores absolute positions by adding the prompt length, so spans ride as offsets
    from the prompt end -- the coordinates that hold wherever the engine expands media placeholders.
    """
    return {
        'question_types': [int(kind) for kind in (meta.get('kinds') or [])],
        'option_counts':
        decision_n_options(meta),
        'question_spans': [[int(s) - prompt_len, int(e) - prompt_len] for s, e in (meta.get('question_spans') or [])],
        # The template nests option spans per question; the pooler reads them flattened in
        # question order (option_counts gives the per-question grouping of the flat list).
        'option_spans':
        [[int(s) - prompt_len, int(e) - prompt_len] for spans in (meta.get('option_spans') or []) for s, e in spans],
    }

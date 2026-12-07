# Copyright (c) ModelScope Contributors. All rights reserved.
"""Self-free helpers growing an InputFeature one turn at a time via the template's ``render_delta``."""

from typing import Any, Optional

from twinkle.data_format import copy_trajectory
from twinkle.template.contract import Continuation, append_and_finalize, engine_input_ids


def encode_appended_turn(
    messages_before: list[dict[str, Any]],
    message: dict[str, Any],
    template: Continuation,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Tokens an assistant turn authored elsewhere contributes, recovered via ``render_delta`` (terminator included).

    The result is what :meth:`Template.append_completion` expects as ``new_tokens``.
    """
    tokens = template.render_delta(
        messages_before, [message], gen_prompt_before=True, gen_prompt_after=False, tools=tools
    )
    if not tokens:
        raise RuntimeError(
            f"Appending {message.get('role')!r} turn added no tokens; the chat template dropped it entirely."
        )
    return tokens


def extend_with_bridge(
    pif: dict[str, Any],
    tool_messages: list[dict[str, Any]],
    template: Continuation,
) -> dict[str, Any] | None:
    """Append tool messages and the next generation prompt as -100 bridge, computed entirely via ``render_delta``.

    Never diff against ``tokenizer.decode(input_ids)``: raw engine output and canonical
    rendering differ in whitespace. Returns ``None`` when the trajectory exceeds
    ``max_length`` and the truncation strategy is ``'delete'``.
    """
    messages_before = list(pif.get("messages") or [])
    messages_after = messages_before + list(tool_messages)

    bridge_ids = template.render_delta(
        messages_before, list(tool_messages), gen_prompt_before=False, gen_prompt_after=True, tools=pif.get("tools")
    )
    if not bridge_ids:
        raise RuntimeError(
            "Bridge computation returned no tokens; tool turn would add nothing (template misconfiguration?)."
        )

    engine_bridge = template.render_delta(
        messages_before, list(tool_messages), gen_prompt_before=False, gen_prompt_after=True,
        tools=pif.get("tools"), engine=True)
    new_pif = append_ids(pif, bridge_ids, template, trainable=False, engine_ids=engine_bridge)
    if new_pif is None:
        # Trajectory exceeds max_length and strategy is 'delete'
        return None
    new_pif["messages"] = copy_trajectory({'messages': messages_after})['messages']
    return new_pif


def append_ids(
    pif: dict[str, Any],
    ids: list[int],
    template: Continuation,
    *,
    trainable: bool,
    engine_ids: list[int] | None = None,
) -> dict[str, Any] | None:
    """Grow the sequence by ``ids``; ``trainable`` says whose tokens they are.

    ``trainable=False`` is an observation (labels -100, mask 0); ``trainable=True``
    is the policy's continuation -- pass sampler-emitted ids, never re-encoded text.
    Shallow copy: multimodal payloads are shared by reference; only top-level keys change.
    """
    labels = pif.get("labels")
    if labels is not None and len(labels) != len(pif.get("input_ids", [])):
        raise RuntimeError(
            f"labels length ({len(labels)}) != input_ids length "
            f"({len(pif.get('input_ids', []))}); cannot safely append tokens."
        )
    result = append_and_finalize(
        copy_trajectory(pif),
        ids,
        scored=trainable,
        sampled=trainable,
        finalize=template.finalize_appended_features,
    )
    if result is None:
        return None
    engine_prefix = engine_input_ids(pif)
    if 'engine_input_ids' in pif or (engine_ids is not None and list(engine_ids) != list(ids)):
        result["engine_input_ids"] = engine_prefix + list(ids if engine_ids is None else engine_ids)
    else:
        result.pop('engine_input_ids', None)
    result["reasoning_started"] = template._reasoning_started(result["input_ids"])
    return result

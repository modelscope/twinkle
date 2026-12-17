# Copyright (c) ModelScope Contributors. All rights reserved.
# The marker pass must render empty tools as None, matching _apply_chat_template's `tools or None`.
from __future__ import annotations

import jinja2
import pytest

from twinkle.template.utils import TokenizeByRound

TEMPLATE = (
    "{% if tools is none %}NONE{% else %}LIST{% endif %}N={{ messages|length }}"
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def _render(messages, tools, add_generation_prompt=False):
    return jinja2.Template(TEMPLATE).render(
        messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)


class _CharTokenizer:
    """A fast tokenizer stand-in: character ids, exact offsets, real jinja chat template."""

    is_fast = True
    chat_template = TEMPLATE
    special_tokens_map = {}

    def get_chat_template(self, chat_template=None, tools=None):
        return self.chat_template

    def apply_chat_template(self, messages, **options):
        return _render(messages, options.get('tools'), options.get('add_generation_prompt', False))

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {'input_ids': [ord(c) for c in text],
                'offset_mapping': [(i, i + 1) for i in range(len(text))]}


def _encode_func(trajectory, add_generation_prompt=False, **kwargs):
    # mirrors Template._apply_chat_template: tools or None
    text = _render(trajectory['messages'], list(trajectory.get('tools') or []) or None,
                   add_generation_prompt)
    return {'input_ids': [ord(c) for c in text]}


def test_empty_tools_marker_matches_the_real_render_and_keeps_the_fast_path():
    trajectory = {'messages': [{'role': 'user', 'content': 'q'},
                               {'role': 'assistant', 'content': 'a'}],
                  'tools': []}
    ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
        _CharTokenizer(), _encode_func, trajectory)
    text = _render(trajectory['messages'], None)
    assert ids == [ord(c) for c in text]
    # the assistant's owned span (content + its closing suffix, opener excluded) is trained
    position = text.index('<|assistant|>') + len('<|assistant|>')
    end = text.index('<|end|>', position) + len('<|end|>')
    expected = [-100] * len(text)
    for i in range(position, end):
        expected[i] = ids[i]
    assert labels == expected


def test_prefix_unstable_fallback_is_what_the_marker_mismatch_would_hit():
    """Control: the round-by-round path cannot serve this template, so keeping the fast path
    is required, not an optional optimization."""
    trajectory = {'messages': [{'role': 'user', 'content': 'q'},
                               {'role': 'assistant', 'content': 'a'}],
                  'tools': []}

    def list_marker_tokenizer():
        tok = _CharTokenizer()
        original = tok.apply_chat_template

        def apply_chat_template(messages, **options):
            if options.get('tools') is None and 'tokenize' in options:
                options = {**options, 'tools': []}  # deliberate mismatch with the real render's None
            return original(messages, **options)

        tok.apply_chat_template = apply_chat_template
        return tok

    with pytest.raises(ValueError, match='not prefix-stable'):
        TokenizeByRound.tokenize_with_assistant_labels(
            list_marker_tokenizer(), _encode_func, trajectory)

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import jinja2
import pytest

from twinkle.template.utils import _assistant_content_cut

TEMPLATE = jinja2.Template(
    "{% for m in messages %}<|{{ m['role'] }}|>"
    "{% if render_reasoning and m['reasoning_content'] is defined %}{{ m['reasoning_content'] }}{% endif %}"
    "{{ m['content'] }}<|end|>{% endfor %}")

MESSAGES = [
    {'role': 'user', 'content': 'q'},
    {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'thought'},
    {'role': 'user', 'content': 'q2'},
]
HEADER = '<|user|>q<|end|><|assistant|>'


def _span(render_reasoning):
    rendered = TEMPLATE.render(messages=MESSAGES, render_reasoning=render_reasoning)
    start = len(HEADER)
    end = rendered.index('<|end|>', start)
    return start, end


def test_reasoning_stripping_history_cuts_cleanly_on_the_content_sentinel():
    start, end = _span(render_reasoning=False)
    cut = _assistant_content_cut(TEMPLATE, {'render_reasoning': False}, MESSAGES, 1, start, end)
    assert cut == 0  # content begins right at the ownership span


def test_reasoning_rendering_history_still_cuts_at_the_reasoning():
    start, end = _span(render_reasoning=True)
    cut = _assistant_content_cut(TEMPLATE, {'render_reasoning': True}, MESSAGES, 1, start, end)
    # reasoning renders BEFORE content: the span starts at the reasoning sentinel, not content
    assert cut == 0
    assert end - start == len('thought') + len('answer')


def test_unlocatable_content_still_fails_loudly():
    template = jinja2.Template('{% for m in messages %}<|{{ m["role"] }}|>{% endfor %}')
    with pytest.raises(ValueError, match='cannot be located'):
        _assistant_content_cut(template, {}, MESSAGES, 1, 0, 10)

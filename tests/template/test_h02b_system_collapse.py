# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T43: _collapse_system_messages blank-line-joins block content too.

The string path already joined with "\\n\\n"; the block (multimodal) path concatenated as-is,
so folded system instructions rendered as one run-on sentence and diverged from the swift
encoder's join (17-F-1). Empty content contributes no block and no separator.
"""
from __future__ import annotations

from twinkle.template.base import Template


def test_block_system_messages_collapse_with_a_blank_line_separator():
    messages = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'A'}]},
        {'role': 'system', 'content': [{'type': 'text', 'text': 'B'}]},
        {'role': 'user', 'content': 'q'},
    ]
    out = Template._collapse_system_messages(messages)
    assert len(out) == 2
    assert out[0]['content'] == [
        {'type': 'text', 'text': 'A'},
        {'type': 'text', 'text': '\n\n'},
        {'type': 'text', 'text': 'B'},
    ]
    assert out[1] == messages[2]


def test_empty_system_content_adds_no_block_and_no_separator():
    messages = [
        {'role': 'system', 'content': ''},
        {'role': 'system', 'content': [{'type': 'text', 'text': 'B'}]},
        {'role': 'system', 'content': [{'type': 'text', 'text': 'C'}]},
    ]
    out = Template._collapse_system_messages(messages)
    assert out[0]['content'] == [
        {'type': 'text', 'text': 'B'},
        {'type': 'text', 'text': '\n\n'},
        {'type': 'text', 'text': 'C'},
    ]

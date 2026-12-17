# Copyright (c) ModelScope Contributors. All rights reserved.
"""PrivilegedView row sources: an off-policy encoded row carries its response tokens only in its
labels, and OPSD must refuse a row without the privileged context instead of scoring it unhinted.
"""
import pytest

from twinkle.processor import PrivilegedView


class _StubTemplate:
    """Encodes the assistant turn's ids verbatim at the trainable tail, like the dev Template."""

    def __init__(self):
        self.modes = []
        self.rows = []

    def set_mode(self, mode):
        self.modes.append(mode)

    def encode(self, row):
        self.rows.append(row)
        messages = row.get('messages') or []
        ids = messages[-1].get('content') if messages and messages[-1].get('role') == 'assistant' else []
        return {'input_ids': [1, 2] + list(ids), 'labels': [-100, -100] + list(ids)}


def _row(*, with_ids):
    row = {
        'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}],
        'labels': [-100, -100, 11, 12],
        'teacher_prompt': 'hint',
    }
    if with_ids:
        row['response_token_ids'] = [11, 12]
    return row


@pytest.mark.parametrize('with_ids', [True, False])
def test_encodes_from_declared_ids_or_from_labels(with_ids):
    template = _StubTemplate()
    view = PrivilegedView(template=template)
    features = view([_row(with_ids=with_ids)])
    assert len(features) == 1
    assert features[0]['labels'] == [-100, -100, 11, 12]
    assert template.rows[-1]['messages'][0]['content'] == 'hint'
    assert template.modes == ['train']


def test_require_teacher_prompt_refuses_a_row_without_one():
    view = PrivilegedView(template=_StubTemplate())
    bare = {'messages': [{'role': 'user', 'content': 'q'}], 'response_token_ids': [11]}
    with pytest.raises(ValueError, match='teacher_prompt'):
        view([bare], require_teacher_prompt=True)
    # the policy path's default still passes such a row through untouched
    assert view([bare]) == [bare]


def test_a_row_without_labels_or_ids_is_refused():
    view = PrivilegedView(template=_StubTemplate())
    row = _row(with_ids=False)
    del row['labels']
    with pytest.raises(ValueError, match='response_token_ids or labelled'):
        view([row])
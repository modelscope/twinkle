# Copyright (c) ModelScope Contributors. All rights reserved.
"""The remote seam must tensorize FLAT numeric lists only, like the local InputProcessor.

``twinkle_handlers.tensorize_flat_lists`` is the remote counterpart of
``twinkle/processor/base.py:217`` (``isinstance(value[0], (int, float, np.number))``). The previous
implementation drilled THROUGH nesting to the first scalar, so a multi-doc reranker row -- one token
list per positive/negative, with DIFFERENT lengths -- reached ``torch.tensor`` as a ragged nested
list and raised ``ValueError: expected sequence of length 26 at dim 1 (got 27)``. Locally the same
row stays a list and the processor's per-candidate flatten splits it, so the two seams disagreed.

Reverse control included: the old drill-down rule is replayed here and MUST raise on the same row,
so the test demonstrably kills the defect rather than merely describing the fix.
Pure CPU: no model, no ray, no network.
"""
import pytest
import torch

from twinkle_server.model.twinkle_handlers import tensorize_flat_lists


def _reranker_row():
    # 1 positive (26 tokens) + 2 negatives (27, 26) -- the real RHR-1e payload shape.
    return {
        'input_ids': [[1] * 26, [2] * 27, [3] * 26],
        'labels': [1, 0, 0],
        'length': [26, 27, 26],
    }


def test_ragged_multi_doc_row_stays_a_list():
    row = _reranker_row()
    tensorize_flat_lists(row)  # must not raise
    assert isinstance(row['input_ids'], list), 'multi-doc input_ids must reach the flatten as a list'
    assert [len(doc) for doc in row['input_ids']] == [26, 27, 26]
    # the flat per-row fields still ride tensors
    assert isinstance(row['labels'], torch.Tensor) and row['labels'].tolist() == [1, 0, 0]
    assert isinstance(row['length'], torch.Tensor) and row['length'].tolist() == [26, 27, 26]


def test_old_drill_down_rule_raises_on_the_same_row():
    """Reverse: replay the removed rule; it must reproduce the observed ValueError."""
    def first_element(data):
        while isinstance(data, list):
            if len(data) == 0:
                return None
            data = data[0]
        return data

    row = _reranker_row()
    with pytest.raises(ValueError, match='expected sequence of length 26 at dim 1'):
        for key in row:
            if isinstance(row[key], list) and isinstance(first_element(row[key]), (int, float)):
                row[key] = torch.tensor(row[key])


def test_flat_numeric_list_is_tensorized():
    row = {'input_ids': [1, 2, 3], 'attention_mask': [1.0, 1.0, 0.0]}
    tensorize_flat_lists(row)
    assert isinstance(row['input_ids'], torch.Tensor)
    assert isinstance(row['attention_mask'], torch.Tensor)


def test_dedicated_tensor_keys_keep_riding_tensors_when_nested():
    # mrope position_ids is a RECTANGULAR nested list; to_tensor tensorizes it unconditionally.
    row = {'position_ids': [[0, 1, 2], [0, 1, 2], [0, 1, 2]],
           'completion_mask': [[1, 1], [0, 1]],
           'mm_token_type_ids': [[0, 0], [1, 1]],
           'routed_experts': [[0, 1], [2, 3]]}
    tensorize_flat_lists(row)
    for key in row:
        assert isinstance(row[key], torch.Tensor), key


def test_non_list_empty_and_scalar_values_are_untouched():
    row = {'input_ids': [], 'labels': 1, 'text': 'abc', 'position_ids': None,
           'already': torch.tensor([1, 2])}
    before = dict(row)
    tensorize_flat_lists(row)
    assert row['input_ids'] == [] and row['labels'] == 1 and row['text'] == 'abc'
    assert row['position_ids'] is None
    assert row['already'] is before['already']


def test_nested_non_dedicated_field_is_left_for_the_processor():
    # A nested field that is NOT one of to_tensor's dedicated keys stays a list, so the
    # processor/collator owns it -- the same choice the local seam makes.
    row = {'some_nested': [[1, 2], [3, 4]]}
    tensorize_flat_lists(row)
    assert isinstance(row['some_nested'], list)

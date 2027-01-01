# Copyright (c) ModelScope Contributors. All rights reserved.
"""Turn spans for list and array encodings of a multi-turn rollout."""

import numpy as np
import pytest

from twinkle.data_format import trainable_runs, turn_token_spans


@pytest.mark.parametrize('as_array', [list, np.asarray])
def test_trainable_runs_preserves_assistant_turn_boundaries(as_array):
    # Output-order labels and mask must be rolled back to input order.
    # Positions 2, 3 and 6 are policy tokens; intervening tokens are tool observations.
    encoded = {
        'input_ids': as_array([10, 11, 12, 13, 14, 15, 16, 17]),
        'labels': as_array([-100, 12, 13, 14, -100, 16, -100, -100]),
        'completion_mask': as_array([0, 1, 1, 0, 0, 1, 0, 0]),
    }
    assert trainable_runs(encoded) == [[2, 3], [6]]
    assert turn_token_spans(encoded) == [(0, 2), (2, 3)]


def test_array_encodings_without_completion_mask():
    encoded = {
        'input_ids': np.array([10, 11, 12]),
        'labels': np.array([11, 12, -100]),
    }
    assert turn_token_spans(encoded) == [(0, 2)]


def test_empty_array_encoding_has_no_turns():
    assert trainable_runs({'input_ids': np.array([], dtype=int), 'labels': np.array([], dtype=int)}) == []
    assert turn_token_spans({}) == []


def test_array_mask_length_mismatch_is_still_rejected():
    encoded = {
        'input_ids': np.array([1, 2]),
        'labels': np.array([2, -100]),
        'completion_mask': np.array([1]),
    }
    with pytest.raises(ValueError, match='does not match labels'):
        trainable_runs(encoded)

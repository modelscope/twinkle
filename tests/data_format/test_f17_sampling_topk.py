# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row P09: topk_head / sampled_token_logprobs keep ragged sampler widths (G57 probe contract).

Kills: P09 -- padding / truncating the ragged k+1 rows, or picking the wrong scalar, breaks the
score-centering alignment. Reverse: pad every row to a uniform width and the width-preservation
assertions go red.
Oracle: hand-built candidate lists; expected ids / scalars looked up by hand (G57 VERDICT probe
table: uniform k8/k9, ragged 8/9, scalar-only, missing-token raise, length-mismatch raise).
"""
import pytest

from twinkle.data_format.sampling import sampled_token_logprobs, topk_head


def _row(sampled, k, extra=False):
    entries = [(sampled, -0.25)] + [(1000 + i, -1.0 - i) for i in range(k - 1)]
    if extra:
        entries.append((9999, -9.0))
    return entries


def test_uniform_k8_widths_and_scalars():
    tokens = [10, 11, 12]
    logprobs = [_row(t, 8) for t in tokens]
    ids, logps = topk_head(tokens, logprobs)
    assert [len(r) for r in ids] == [8, 8, 8]
    assert [len(r) for r in logps] == [8, 8, 8]
    assert sampled_token_logprobs(tokens, logprobs) == [-0.25, -0.25, -0.25]
    assert [r[0] for r in ids] == tokens


def test_ragged_8_9_rows_are_preserved_not_padded():
    tokens = [10, 11, 12, 13]
    logprobs = [_row(t, 8, extra=(i % 2 == 0)) for i, t in enumerate(tokens)]
    ids, logps = topk_head(tokens, logprobs)
    assert [len(r) for r in ids] == [9, 8, 9, 8]
    assert [len(r) for r in logps] == [9, 8, 9, 8]
    # the sampled token's scalar is its own entry, not the row max or position 0 blindly
    assert sampled_token_logprobs(tokens, logprobs) == [-0.25] * 4
    assert ids[0][-1] == 9999 and logps[0][-1] == -9.0


def test_scalar_only_positions_become_width_one_heads():
    tokens = [5, 6]
    logprobs = [-0.5, -1.5]
    ids, logps = topk_head(tokens, logprobs)
    assert ids == [[5], [6]]
    assert logps == [[-0.5], [-1.5]]
    assert sampled_token_logprobs(tokens, logprobs) == [-0.5, -1.5]


def test_scalar_lookup_matches_the_sampled_token_not_the_first_entry():
    tokens = [7]
    logprobs = [[(999, -0.1), (7, -2.0), (888, -3.0)]]
    assert sampled_token_logprobs(tokens, logprobs) == [-2.0]


def test_missing_sampled_token_raises():
    with pytest.raises(RuntimeError, match='missing from its returned logprobs'):
        sampled_token_logprobs([1050], [[(999999, -1.0), (999998, -2.0)]])


def test_length_mismatch_raises():
    with pytest.raises(RuntimeError, match='same length'):
        topk_head([1, 2], [[(1, -0.5)]])

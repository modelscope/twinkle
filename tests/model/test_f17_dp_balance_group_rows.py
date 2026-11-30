# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 04-D-4 / R-1 / P05 (twinkle side): dp_balance plans variable-row blocks (group_rows).

Kills: 04-D-4 / R-1 -- multi-row episodes under segment_policy='collect' used to skip DP balance
for the whole batch. Reverse: drop the ``group_rows`` branch (plan with fixed group_size only)
and the whole-block / non-identity assertions go red.
Oracle: hand-derived block membership and boundary arithmetic, not another planner call.
"""
import pytest

from twinkle.model.dp_balance import plan_dp_balance_for_lengths


def _rank_sets(order, dp_size):
    size = len(order) // dp_size
    return [set(order[rank * size:(rank + 1) * size]) for rank in range(dp_size)]


def _blocks(group_rows):
    blocks, start = [], 0
    for count in group_rows:
        blocks.append(set(range(start, start + count)))
        start += count
    return blocks


def test_variable_blocks_stay_whole_on_one_rank():
    group_rows = [3, 3, 1, 1]
    lengths = [10, 9, 8, 7, 6, 5, 4, 3]
    plan = plan_dp_balance_for_lengths(lengths, 2, padding_free=True, group_rows=group_rows)
    blocks = _blocks(group_rows)
    for rank_rows in _rank_sets(plan.order, 2):
        # every block is either fully inside or fully outside this rank
        assert all(rank_rows & b in (set(), b) for b in blocks)
    # the original order is NOT boundary-aligned here (prefix sums 0,3,6,7,8 miss 4),
    # so a real variable-block plan must have been built
    assert plan.strategy in ('boundary_fill', 'boundary_pack')


def test_greedy_without_a_solution_keeps_the_identity_order():
    # one 5-row block cannot fit any 4-row rank: no boundary plan exists
    plan = plan_dp_balance_for_lengths([8, 7, 6, 5, 4, 3, 2, 1], 2, padding_free=True,
                                       group_rows=[5, 1, 1, 1])
    assert plan.order == list(range(8))
    assert plan.strategy == 'identity'


def test_group_rows_must_cover_the_batch_exactly():
    with pytest.raises(ValueError, match='covers'):
        plan_dp_balance_for_lengths([1] * 8, 2, padding_free=True, group_rows=[3, 3, 1])


@pytest.mark.parametrize('rows', [[0, 4, 4], [-1, 4, 5], []])
def test_group_rows_must_be_positive_counts(rows):
    with pytest.raises(ValueError, match='positive row counts'):
        plan_dp_balance_for_lengths([1] * 8, 2, padding_free=True, group_rows=rows)


def test_equal_group_rows_match_the_group_size_path():
    lengths = [32, 8, 16, 4, 24, 12, 20, 6]
    via_rows = plan_dp_balance_for_lengths(lengths, 2, padding_free=True, group_rows=[2, 2, 2, 2])
    via_size = plan_dp_balance_for_lengths(lengths, 2, padding_free=True, group_size=2)
    assert via_rows.order == via_size.order
    assert via_rows.strategy == via_size.strategy


def test_boundary_aligned_variable_blocks_may_keep_identity():
    group_rows = [1, 3, 3, 1]  # prefix sums 0,1,4,7,8: rank boundary 4 falls between blocks
    lengths = [1, 1, 1, 1, 1, 1, 1, 1]
    plan = plan_dp_balance_for_lengths(lengths, 2, padding_free=True, group_rows=group_rows)
    blocks = _blocks(group_rows)
    for rank_rows in _rank_sets(plan.order, 2):
        assert all(rank_rows & b in (set(), b) for b in blocks)
    assert plan.order == list(range(8))  # equal workloads: ties keep identity

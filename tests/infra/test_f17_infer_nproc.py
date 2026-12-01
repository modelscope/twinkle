# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows P04 / 13-D-1 (twinkle side): ResourceManager.infer_nproc_per_node, hand-computed.

Kills: P04 / 13-D-1 -- the stride used to be the driver-local device count or the raw rank span.
Reverse: return ``rank_span`` instead of ``min(span, per_node)`` and the (16, [8, 4]) -> 8
assertion goes red; drop the raise and the no-device assertion goes red.
Oracle: min(rank_span, max alive-node device count), computed by hand per case.
"""
import pytest

from twinkle.infra._ray.resource_manager import ResourceManager


def _node(gpus, alive=True):
    return {'Alive': alive, 'Resources': {'GPU': gpus, 'CPU': 64}}


@pytest.mark.parametrize('span, nodes, expected', [
    (16, [_node(8), _node(4)], 8),   # two nodes, heterogeneous: the largest alive report wins
    (5, [_node(8), _node(4)], 5),    # whole allocation fits one node: the span itself
    (8, [_node(8)], 8),              # exact fit
    (16, [_node(16, alive=False), _node(8)], 8),  # a dead node's devices do not count
    (4, [_node(8), {'Alive': True, 'Resources': {'CPU': 64}}], 4),  # missing key reads as 0; span fits
])
def test_stride_is_min_of_span_and_largest_alive_per_node(span, nodes, expected):
    assert ResourceManager.infer_nproc_per_node('GPU', span, nodes=nodes) == expected


def test_no_alive_device_reports_fails_loudly():
    with pytest.raises(ValueError, match='no alive node'):
        ResourceManager.infer_nproc_per_node('GPU', 8, nodes=[_node(0), _node(8, alive=False)])


def test_empty_cluster_fails_loudly():
    with pytest.raises(ValueError, match='no alive node'):
        ResourceManager.infer_nproc_per_node('GPU', 8, nodes=[])

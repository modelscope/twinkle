import importlib.util
import pytest
from pathlib import Path

source = Path(__file__).resolve().parents[4] / 'src/twinkle/model/transformers/strategy/_groups.py'
spec = importlib.util.spec_from_file_location('fsdp_process_groups', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Distributed:

    def __init__(self):
        self.calls = []

    def new_group(self, ranks):
        self.calls.append(tuple(ranks))
        return tuple(ranks)


def test_every_rank_creates_all_node_groups_in_identical_order():
    orders = []
    for rank in range(40):
        distributed = Distributed()
        group = module.new_node_local_group(distributed, rank, 40, 8)
        assert group == tuple(range(rank // 8 * 8, (rank // 8 + 1) * 8))
        orders.append(distributed.calls)
    assert all(order == orders[0] for order in orders)
    assert orders[0] == [tuple(range(start, start + 8)) for start in range(0, 40, 8)]


def test_single_node_creates_one_group_and_invalid_topology_is_rejected():
    distributed = Distributed()
    assert module.new_node_local_group(distributed, 1, 2, 2) == (0, 1)
    assert distributed.calls == [(0, 1)]
    with pytest.raises(ValueError, match='topology'):
        module.new_node_local_group(distributed, 0, 5, 2)


def test_isolated_ray_actor_needs_no_sibling_process_group():
    distributed = Distributed()
    for rank in range(40):
        assert module.new_node_local_group(distributed, rank, 40, 1) is None
    assert distributed.calls == []

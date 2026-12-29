# Copyright (c) ModelScope Contributors. All rights reserved.
import types

import pytest
import torch

from twinkle.model.megatron.moe.router_replay import RouterReplay, check_replay_indices, replay_index_dtype


@pytest.mark.parametrize('num_experts,expected', [(8, torch.uint8), (256, torch.uint8), (257, torch.int32), (None,
                                                                                                            torch.int32)])
def test_replay_index_dtype_covers_every_expert(num_experts, expected):
    """uint8 only when it can represent every expert id; a wider record must widen the dtype."""
    assert replay_index_dtype(num_experts) == expected


def test_check_replay_indices_rejects_out_of_range():
    """An id at or above num_experts would silently address another expert on replay."""
    with pytest.raises(RuntimeError, match=r'outside \[0, 128\)'):
        check_replay_indices(torch.tensor([[0, 300]]), 128)


def test_check_replay_indices_accepts_valid_and_empty():
    check_replay_indices(torch.tensor([[0, 127]]), 128)
    check_replay_indices(torch.empty((0, ), dtype=torch.int32), 128)
    check_replay_indices(torch.tensor([[0, 5]]), None)


@pytest.mark.parametrize('dtype', [torch.int32, torch.uint16, torch.int64])
def test_expand_hybrid_routing_layers_maps_logical_rows_to_moe_slots(dtype):
    routed = torch.arange(3 * 2 * 2).reshape(3, 2, 2).to(dtype)
    cfg = types.SimpleNamespace(hybrid_layer_pattern='DEDEDE', num_layers=6)
    expanded = RouterReplay._expand_hybrid_routing_layers(routed, cfg, 6)
    assert expanded.shape == (6, 2, 2)
    assert torch.equal(expanded[1], routed[0].to(torch.int64))
    assert torch.equal(expanded[3], routed[1].to(torch.int64))
    assert torch.equal(expanded[5], routed[2].to(torch.int64))
    assert expanded[[0, 2, 4]].abs().sum() == 0


def test_expand_hybrid_routing_layers_leaves_non_hybrid_shapes_untouched():
    routed = torch.arange(3 * 2 * 2).reshape(3, 2, 2)
    # Wrong pattern length, or a pattern without matching MoE slots: pass through so the caller
    # still fails loudly on the layer-count check.
    for cfg in (types.SimpleNamespace(hybrid_layer_pattern='DEDE', num_layers=6),
                types.SimpleNamespace(hybrid_layer_pattern='D-D-D-', num_layers=6),
                types.SimpleNamespace(num_layers=6)):
        assert torch.equal(RouterReplay._expand_hybrid_routing_layers(routed, cfg, 6), routed)


def test_expand_hybrid_routing_layers_drops_dense_blocks_in_paired_pattern():
    # GLM5-style pattern: 3 dense K- blocks + 2 MoE DE blocks = 5 logical blocks, 10 layers.
    # Sampler exports one row per logical block; dense FFN rows drop out and DE rows land on 2*block+1.
    routed = torch.arange(5 * 2 * 2).reshape(5, 2, 2)
    cfg = types.SimpleNamespace(hybrid_layer_pattern='K-K-K-DEDE', num_layers=10)
    expanded = RouterReplay._expand_hybrid_routing_layers(routed, cfg, 10)
    assert expanded.shape == (10, 2, 2)
    assert torch.equal(expanded[7], routed[3].to(torch.int64))
    assert torch.equal(expanded[9], routed[4].to(torch.int64))
    assert expanded[[0, 1, 2, 3, 4, 5, 6, 8]].abs().sum() == 0


def test_expand_hybrid_routing_layers_maps_moe_only_rows_when_pattern_has_dense_blocks():
    routed = torch.arange(2 * 2 * 2).reshape(2, 2, 2)
    cfg = types.SimpleNamespace(hybrid_layer_pattern='K-K-K-DEDE', num_layers=10)
    expanded = RouterReplay._expand_hybrid_routing_layers(routed, cfg, 10)
    assert torch.equal(expanded[7], routed[0].to(torch.int64))
    assert torch.equal(expanded[9], routed[1].to(torch.int64))
    assert expanded[[0, 1, 2, 3, 4, 5, 6, 8]].abs().sum() == 0


def test_set_router_replay_data_targets_hybrid_moe_routers_by_layer_number(monkeypatch):
    import torch.nn as nn

    from megatron.core.transformer.moe.router import TopKRouter

    from twinkle import Platform

    class RecordingReplay:
        def __init__(self):
            self.targets = []

        def set_target_indices(self, target):
            self.targets.append(target)

    class RecordingRouter(TopKRouter):
        def __init__(self, layer_number):
            nn.Module.__init__(self)
            self.layer_number = layer_number
            self.router_replay = RecordingReplay()

    layer_router_2, layer_router_4 = RecordingRouter(2), RecordingRouter(4)
    decoder = nn.Module()
    decoder.layers = nn.ModuleList([layer_router_2, layer_router_4])
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(num_layers=4, hybrid_layer_pattern='DEDE'), decoder=decoder)

    monkeypatch.setattr(RouterReplay, 'get_local_topk_idx_for_current_rank', staticmethod(lambda routed, *a: routed))
    monkeypatch.setattr(RouterReplay, 'get_local_replay_mask_for_current_rank', staticmethod(lambda *a: None))
    monkeypatch.setattr(Platform, 'get_local_device', staticmethod(lambda: torch.device('cpu')))

    routed = torch.tensor([
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
        ],
    ])  # [bs=1, seq=2, logical_layers=2, topk=2]
    RouterReplay.set_router_replay_data(routed, model)

    assert len(layer_router_2.router_replay.targets) == 1
    assert torch.equal(layer_router_2.router_replay.targets[0], torch.tensor([[0, 1], [4, 5]]))
    assert len(layer_router_4.router_replay.targets) == 1
    assert torch.equal(layer_router_4.router_replay.targets[0], torch.tensor([[2, 3], [6, 7]]))

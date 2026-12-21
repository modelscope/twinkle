# Copyright (c) ModelScope Contributors. All rights reserved.

import torch
from peft.tuners.lora import LoraLayer

from twinkle.model.lora_merge import _lora_base_parameters


class _GroupedBase(torch.nn.Module):
    """Stand-in for a grouped linear: the merge writes weight0..N, not weight."""

    def __init__(self):
        super().__init__()
        self.weight0 = torch.nn.Parameter(torch.zeros(2))
        self.weight1 = torch.nn.Parameter(torch.zeros(2))


class _GroupedLora(LoraLayer, torch.nn.Module):
    """``LoraLayer`` is a mixin, so the fake needs the ``nn.Module`` half spelled out."""

    def __init__(self, base_layer):
        torch.nn.Module.__init__(self)
        LoraLayer.__init__(self, base_layer=base_layer)


def test_snapshot_covers_grouped_base_weights():
    base = _GroupedBase()
    model = torch.nn.Module()
    model.add_module("layer", _GroupedLora(base))

    assert [id(parameter) for parameter in _lora_base_parameters(model)] == [id(base.weight0), id(base.weight1)]

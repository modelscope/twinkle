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


def test_merge_restore_is_opt_in(monkeypatch):
    from twinkle.model import lora_merge

    base = _GroupedBase()
    base.weight0.data.fill_(2.0)
    model = torch.nn.Module()
    model.add_module("layer", _GroupedLora(base))

    class _FakePeftModel(torch.nn.Module):

        def __init__(self, model):
            super().__init__()
            self.add_module('inner', model)

        def merge_adapter(self):
            base.weight0.data.add_(1.0)

        def unmerge_adapter(self):
            # Simulate low-precision unmerge residue.
            base.weight0.data.sub_(0.5)

    fake = _FakePeftModel(model)
    monkeypatch.setattr(lora_merge, 'PeftModel', _FakePeftModel)
    with lora_merge.merge_and_restore_base([fake]):
        pass
    assert base.weight0.data.tolist() == [2.5, 2.5]

    base.weight0.data.fill_(2.0)
    with lora_merge.merge_and_restore_base([fake], restore=True):
        pass
    assert base.weight0.data.tolist() == [2.0, 2.0]

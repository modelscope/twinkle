# Copyright (c) ModelScope Contributors. All rights reserved.
"""Optimizer checkpoint save/load must work with transform=None; a save-side transform
is copy-on-write (live state untouched) and a load-side transform runs before
load_state_dict. ``param_names`` in the param group addresses position-keyed state entries."""

import os

import pytest
import torch
import torch.nn as nn

from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
from twinkle.model.transformers.strategy.sequence_parallel import SequenceParallelStrategy


def _native_fsdp():
    return NativeFSDPStrategy(device_mesh=None)


def _sequence_parallel():
    return SequenceParallelStrategy(device_mesh=None)


STRATEGIES = {'native_fsdp': _native_fsdp, 'sequence_parallel': _sequence_parallel}


def _model_and_optimizer(seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(8, 8)
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [{'params': [p for _, p in named], 'param_names': [n for n, _ in named]}], lr=1e-3)
    return model, optimizer


def _step(model, optimizer, seed):
    torch.manual_seed(seed)
    model(torch.randn(4, 8)).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _state(optimizer):
    return optimizer.state_dict()['state']


def _assert_state_equal(left, right):
    assert set(left) == set(right)
    for key in left:
        assert set(left[key]) == set(right[key]), (key, left[key].keys(), right[key].keys())
        for field in left[key]:
            assert torch.equal(left[key][field], right[key][field]), (key, field)


@pytest.mark.parametrize('strategy_name', sorted(STRATEGIES))
def test_save_without_transform_writes_optimizer_pt(strategy_name, tmp_path):
    strategy = STRATEGIES[strategy_name]()
    assert strategy.needs_wrapped_optimizer_state() is False
    model, optimizer = _model_and_optimizer()
    _step(model, optimizer, seed=1)
    path = str(tmp_path / 'optimizer.pt')
    strategy.save_optimizer_checkpoint(model, optimizer, path)
    assert os.path.isfile(path), 'optimizer.pt was not written without a transform'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    _assert_state_equal(saved['state'], _state(optimizer))


@pytest.mark.parametrize('strategy_name', sorted(STRATEGIES))
def test_load_without_transform_restores_state(strategy_name, tmp_path):
    strategy = STRATEGIES[strategy_name]()
    model, optimizer = _model_and_optimizer()
    _step(model, optimizer, seed=1)
    path = str(tmp_path / 'optimizer.pt')
    strategy.save_optimizer_checkpoint(model, optimizer, path)

    # A second optimizer with DIFFERENT live state must end up equal to the saved one.
    model2, optimizer2 = _model_and_optimizer()
    _step(model2, optimizer2, seed=2)
    assert not torch.equal(_state(optimizer2)[0]['exp_avg'], _state(optimizer)[0]['exp_avg'])
    strategy.load_optimizer_checkpoint(model2, optimizer2, path)
    _assert_state_equal(_state(optimizer2), _state(optimizer))


@pytest.mark.parametrize('strategy_name', sorted(STRATEGIES))
def test_save_with_transform_transforms_saved_tensors_only(strategy_name, tmp_path):
    strategy = STRATEGIES[strategy_name]()
    model, optimizer = _model_and_optimizer()
    _step(model, optimizer, seed=1)
    live_before = {k: {f: v.clone() for f, v in entry.items()} for k, entry in _state(optimizer).items()}
    path = str(tmp_path / 'optimizer.pt')
    strategy.save_optimizer_checkpoint(model, optimizer, path, param_state_transform=lambda name, t: t * 2)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    for key, entry in _state(optimizer).items():
        for field, value in entry.items():
            if value.ndim >= 2:
                assert torch.equal(saved['state'][key][field], value * 2), (key, field)
            else:
                assert torch.equal(saved['state'][key][field], value), (key, field)
    # Copy-on-write: the running optimizer's moments must not be mutated by the save.
    _assert_state_equal(_state(optimizer), live_before)


@pytest.mark.parametrize('strategy_name', sorted(STRATEGIES))
def test_load_with_transform_applies_before_load_state_dict(strategy_name, tmp_path):
    strategy = STRATEGIES[strategy_name]()
    model, optimizer = _model_and_optimizer()
    _step(model, optimizer, seed=1)
    path = str(tmp_path / 'optimizer.pt')
    # Save doubled, load halved: the roundtrip must reproduce the original state exactly
    # (*2 and /2 are exact in fp32), proving the load-side transform ran before load_state_dict.
    strategy.save_optimizer_checkpoint(model, optimizer, path, param_state_transform=lambda name, t: t * 2)
    model2, optimizer2 = _model_and_optimizer()
    _step(model2, optimizer2, seed=2)
    strategy.load_optimizer_checkpoint(model2, optimizer2, path, param_state_transform=lambda name, t: t / 2)
    _assert_state_equal(_state(optimizer2), _state(optimizer))
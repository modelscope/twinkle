# Copyright (c) ModelScope Contributors. All rights reserved.
"""REVIEW-FIX-1206 U2 (item 3): single-process optimizer checkpoint save/load with and without
``param_state_transform``.

Pre-fix, ``torch.save`` sat inside ``if param_state_transform is not None:`` so a single-tenant
run (transform=None) never wrote optimizer.pt, and the load side neither called
``load_state_dict`` nor returned when transform=None. These zero-card tests pin the repaired
contract on the REAL strategies (no mocks of the save/load path):

  - transform=None: optimizer.pt lands on disk and loads back into a fresh optimizer;
  - transform given: the saved tensors are transformed (and the LIVE optimizer state is not
    mutated -- copy-on-write), and a load-side transform is applied before load_state_dict.

The optimizer carries ``param_names`` in its param group (the same construction twinkle's
spectral-hybrid path uses), which is how ``transform_optimizer_state_tensors`` addresses the
position-keyed entries of a plain ``Optimizer.state_dict()``.
"""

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
    # The pre-fix indentation skipped torch.save entirely when transform=None.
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
    # Pre-fix, transform=None skipped load_state_dict AND the return -- state stayed untouched.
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
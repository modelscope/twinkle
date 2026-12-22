# Copyright (c) ModelScope Contributors. All rights reserved.

"""reduce_loss must return (loss * cp_size, count): mcore sums grads unscaled over DP-with-CP
and applies 1/sum(num_tokens), so the effective backward scale must land on 1/count.
"""
from types import SimpleNamespace

import pytest
import torch

LOSS_VALUE = 2.5


def make_strategy(cp_size):
    from twinkle.model.megatron.strategy.megatron import MegatronStrategy

    # reduce_loss only reads device_mesh.cp_world_size; no parallel world is needed.
    strategy = object.__new__(MegatronStrategy)
    strategy.device_mesh = SimpleNamespace(cp_world_size=cp_size)
    return strategy


def effective_scale(cp_size, count_value):
    loss = torch.tensor(LOSS_VALUE, requires_grad=True)
    backward_loss, count, extras = make_strategy(cp_size).reduce_loss(loss, torch.tensor(count_value), None, None)
    assert backward_loss.requires_grad, 'the backward loss must stay in the autograd graph'
    assert extras['loss'].item() == pytest.approx(LOSS_VALUE), 'the reported loss must not carry the CP factor'
    return (backward_loss.item() / LOSS_VALUE) / (cp_size * int(count))


def old_effective_scale(cp_size, count_value):
    """The pre-fix contract: unscaled loss over (count // cp_size).clamp(min=1)."""
    count = max(count_value, 1)
    grad_count = max(count // cp_size, 1) if cp_size > 1 else count
    return 1.0 / (cp_size * grad_count)


@pytest.mark.parametrize('cp_size,count_value', [(2, 8), (4, 12), (2, 2)])
def test_exact_division_matches_the_old_floor_division(cp_size, count_value):
    assert effective_scale(cp_size, count_value) == pytest.approx(old_effective_scale(cp_size, count_value))


@pytest.mark.parametrize('cp_size', [2, 4])
def test_count_one_sentinel_recovers_the_cp_factor(cp_size):
    # GRPO/GPG pass count=1; floor division clamped it back to 1 and lost the cp factor.
    assert effective_scale(cp_size, 1) == pytest.approx(cp_size * old_effective_scale(cp_size, 1))
    assert effective_scale(cp_size, 1) == pytest.approx(1.0)


@pytest.mark.parametrize('cp_size', [1, None])
def test_cp_one_leaves_everything_unchanged(cp_size):
    loss = torch.tensor(LOSS_VALUE, requires_grad=True)
    backward_loss, count, _ = make_strategy(cp_size).reduce_loss(loss, torch.tensor(7), None, None)
    assert backward_loss is loss
    assert int(count) == 7
    assert effective_scale(cp_size or 1, 7) == pytest.approx(old_effective_scale(1, 7))


def _parallel_mpu(vpp=None):
    values = {
        'get_tensor_model_parallel_world_size': 2,
        'get_pipeline_model_parallel_world_size': 1,
        'get_context_parallel_world_size': 1,
        'get_expert_model_parallel_world_size': 1,
        'get_expert_tensor_parallel_world_size': 1,
        'get_virtual_pipeline_model_parallel_world_size': vpp,
    }
    return SimpleNamespace(**{name: (lambda value=value: value) for name, value in values.items()})


def test_reused_model_parallel_accepts_equivalent_layout(monkeypatch):
    from twinkle.model.megatron.strategy import megatron as strategy_mod

    strategy = object.__new__(strategy_mod.MegatronStrategy)
    kwargs = {
        'tensor_model_parallel_size': 2,
        'pipeline_model_parallel_size': 1,
        'context_parallel_size': 1,
        'expert_model_parallel_size': 1,
        'expert_tensor_parallel_size': 1,
        'virtual_pipeline_model_parallel_size': None,
    }
    monkeypatch.setattr(strategy_mod, '_INITIALIZED_PARALLEL_ORDER', 'tp-cp-ep-dp-pp')
    strategy._check_reused_model_parallel(_parallel_mpu(vpp=1), kwargs, 'tp-cp-ep-dp-pp')

    bad = {**kwargs, 'tensor_model_parallel_size': 1}
    with pytest.raises(ValueError, match='different layout'):
        strategy._check_reused_model_parallel(_parallel_mpu(), bad, 'tp-cp-ep-dp-pp')
    with pytest.raises(ValueError, match='different order'):
        strategy._check_reused_model_parallel(_parallel_mpu(), kwargs, 'dp-tp-cp-ep-pp')
    with pytest.raises(ValueError, match='different order'):
        strategy._check_reused_model_parallel(_parallel_mpu(), kwargs, None)
    monkeypatch.setattr(strategy_mod, '_INITIALIZED_PARALLEL_ORDER', None)
    with pytest.raises(ValueError, match='different order'):
        strategy._check_reused_model_parallel(_parallel_mpu(), kwargs, 'tp-cp-ep-dp-pp')

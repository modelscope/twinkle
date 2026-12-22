# Copyright (c) ModelScope Contributors. All rights reserved.
import math

import pytest
import torch
import torch.distributed as dist

from twinkle import torch_util
from twinkle.loss.cross_entropy import CrossEntropyLoss
from twinkle.metric import DPOMetric, LossMetric


def _patch_all_gather(monkeypatch, rank_tensors):
    monkeypatch.setattr(dist, 'is_available', lambda: True)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: len(rank_tensors))
    monkeypatch.setattr(dist, 'get_backend', lambda group=None: 'gloo')

    def fake_all_gather(output, local, group=None):
        for target, values in zip(output, rank_tensors):
            target.copy_(local.new_tensor(values))

    monkeypatch.setattr(dist, 'all_gather', fake_all_gather)


def _loss_row(loss, grad_norm=None, count=2, num_tokens=10):
    # Layout: (value, presence) per schema field, optional flag, row-valid flag.
    return [
        loss,
        1.0,
        float(count),
        1.0,
        0.0 if grad_norm is None else float(grad_norm),
        0.0 if grad_norm is None else 1.0,
        float(num_tokens),
        1.0,
        0.0,
        1.0,
    ]


def test_scalar_gather_preserves_nan_none_and_int_types(monkeypatch):
    metric = LossMetric(None, object(), is_training=True)
    _patch_all_gather(monkeypatch, [_loss_row(1.5, None, count=2, num_tokens=10),
                                    _loss_row(float('nan'), 0.5, count=4, num_tokens=20)])

    rows = metric._gather_scalar_rows([{
        'loss': 1.5,
        'count': 2,
        'grad_norm': None,
        'num_tokens': 10,
        'channel_loss': {},
    }])

    assert len(rows) == 2
    assert rows[0] == {'loss': 1.5, 'count': 2, 'grad_norm': None, 'num_tokens': 10, 'channel_loss': {}}
    assert type(rows[0]['count']) is int and type(rows[0]['num_tokens']) is int
    assert math.isnan(rows[1]['loss'])
    assert rows[1]['grad_norm'] == 0.5


@pytest.mark.parametrize('bad_position', ['optional', 'valid'])
def test_scalar_gather_falls_back_when_any_rank_requests_object_path(monkeypatch, bad_position):
    metric = LossMetric(None, object(), is_training=True)
    bad = _loss_row(1.0)
    if bad_position == 'optional':
        bad[8] = 1.0
    else:
        bad[9] = 0.0
    _patch_all_gather(monkeypatch, [_loss_row(1.0), bad])

    rows = metric._gather_scalar_rows([{
        'loss': 1.0,
        'count': 2,
        'grad_norm': None,
        'num_tokens': 10,
        'channel_loss': {},
    }])

    assert rows is None


def test_loss_metric_calculate_keeps_nan_observable(monkeypatch):
    metric = LossMetric(object(), object(), is_training=True)
    metric.total_loss = float('nan')
    metric.total_count = 2
    metric.num_tokens = 2
    metric.grad_norm = None
    _patch_all_gather(monkeypatch, [_loss_row(float('nan'), count=2, num_tokens=2)] * 2)

    results = metric.calculate()

    assert results['loss'] == 'nan'
    assert results['train/n_trainable_tokens'] == 4


def test_real_sum_loss_num_tokens_keeps_scalar_fast_path(monkeypatch):
    assert LossMetric._encode_scalar_field(2.0, 'int') == (2.0, 1, True)
    assert LossMetric._encode_scalar_field(2.5, 'int')[2] is False
    loss = CrossEntropyLoss(reduction='sum')
    inputs = {'labels': torch.tensor([[0, 1, -100]])}
    outputs = {'logps': torch.tensor([[-0.1, -0.2, -0.3]])}
    loss_output = loss(inputs, outputs)
    assert float(loss_output['num_tokens']) == 2.0

    metric = LossMetric(object(), object(), is_training=True)
    metric.accumulate(inputs, loss_output, loss_reduction='sum')
    assert metric.num_tokens == 2 and type(metric.num_tokens) is int

    monkeypatch.setattr(dist, 'is_available', lambda: True)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(dist, 'get_backend', lambda group=None: 'gloo')

    def replicate_all_gather(output, local, group=None):
        for target in output:
            target.copy_(local)

    monkeypatch.setattr(dist, 'all_gather', replicate_all_gather)
    monkeypatch.setattr(torch_util, 'gather_object', lambda *a, **k: pytest.fail('scalar path fell back'))

    results = metric.calculate()

    assert results['train/n_trainable_tokens'] == 4
    assert type(results['train/n_trainable_tokens']) is int


def test_dpo_scalar_schema_round_trips_bool_and_int(monkeypatch):
    metric = DPOMetric(None, object(), beta=0.1)
    row = {
        'chosen_logps': -1.5,
        'rejected_logps': -2.5,
        'ref_chosen_logps': -1.0,
        'ref_rejected_logps': -2.0,
        'chosen_rewards': 0.05,
        'rejected_rewards': 0.05,
        'reward_margin': 0.0,
        'reward_correct': 3,
        'count': 4,
        'has_rewards': True,
    }

    def replicate_all_gather(output, local, group=None):
        for target in output:
            target.copy_(local)

    monkeypatch.setattr(dist, 'is_available', lambda: True)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(dist, 'get_backend', lambda group=None: 'gloo')
    monkeypatch.setattr(dist, 'all_gather', replicate_all_gather)

    rows = metric._gather_scalar_rows([row])

    assert rows == [row, row]
    assert type(rows[0]['reward_correct']) is int
    assert type(rows[0]['count']) is int
    assert type(rows[0]['has_rewards']) is bool

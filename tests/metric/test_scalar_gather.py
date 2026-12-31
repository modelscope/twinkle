# Copyright (c) ModelScope Contributors. All rights reserved.
import math

import pytest
import torch

from twinkle import torch_util
from twinkle.loss.cross_entropy import CrossEntropyLoss
from twinkle.metric import DPOMetric, LossMetric


def _run_2rank(worker, init_file, *args):
    import torch.multiprocessing as mp

    mp.spawn(worker, args=(init_file, *args), nprocs=2, join=True)


def _init_gloo(rank, init_file):
    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)


def _loss_row(loss, grad_norm=None, count=2, num_tokens=10):
    return {'loss': loss, 'count': count, 'grad_norm': grad_norm, 'num_tokens': num_tokens, 'channel_loss': {}}


def _row_gather_worker(rank, init_file):
    import torch.distributed as dist

    _init_gloo(rank, init_file)
    try:
        metric = LossMetric(None, dist.group.WORLD, is_training=True)
        row = _loss_row(1.5 if rank == 0 else float('nan'), None if rank == 0 else 0.5,
                        2 if rank == 0 else 4, 10 if rank == 0 else 20)

        rows = metric._gather_scalar_rows([row])

        assert rows is not None and len(rows) == 2
        assert rows[0] == _loss_row(1.5, None, 2, 10)
        assert type(rows[0]['count']) is int and type(rows[0]['num_tokens']) is int
        assert math.isnan(rows[1]['loss']) and rows[1]['grad_norm'] == 0.5
    finally:
        dist.destroy_process_group()


def _fallback_worker(rank, init_file, bad_position):
    import torch.distributed as dist

    _init_gloo(rank, init_file)
    try:
        metric = LossMetric(None, dist.group.WORLD, is_training=True)
        row = _loss_row(1.0)
        if rank == 1:
            if bad_position == 'optional':
                row['channel_loss'] = {'x': [1.0, 2.0]}
            else:
                row['count'] = 2.5

        assert metric._gather_scalar_rows([row]) is None
    finally:
        dist.destroy_process_group()


def _calculate_worker(rank, init_file, mode):
    import torch.distributed as dist

    _init_gloo(rank, init_file)
    try:
        metric = LossMetric(object(), dist.group.WORLD, is_training=True)
        if mode == 'nan':
            metric.total_loss = float('nan')
            metric.total_count = 2
            metric.num_tokens = 2
            metric.grad_norm = None
            results = metric.calculate()
            assert results['loss'] == 'nan'
            assert results['train/n_trainable_tokens'] == 4
        else:
            torch_util.gather_object = lambda *args, **kwargs: pytest.fail('scalar path fell back')
            loss = CrossEntropyLoss(reduction='sum')
            inputs = {'labels': torch.tensor([[0, 1, -100]])}
            outputs = {'logps': torch.tensor([[-0.1, -0.2, -0.3]])}
            loss_output = loss(inputs, outputs)
            assert float(loss_output['num_tokens']) == 2.0
            metric.accumulate(inputs, loss_output, loss_reduction='sum')
            assert metric.num_tokens == 2 and type(metric.num_tokens) is int
            results = metric.calculate()
            assert results['train/n_trainable_tokens'] == 4
            assert type(results['train/n_trainable_tokens']) is int
    finally:
        dist.destroy_process_group()


def _dpo_gather_worker(rank, init_file):
    import torch.distributed as dist

    _init_gloo(rank, init_file)
    try:
        metric = DPOMetric(None, dist.group.WORLD, beta=0.1)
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

        rows = metric._gather_scalar_rows([row])

        assert rows == [row, row]
        assert type(rows[0]['reward_correct']) is int
        assert type(rows[0]['count']) is int
        assert type(rows[0]['has_rewards']) is bool
    finally:
        dist.destroy_process_group()


def test_scalar_gather_preserves_nan_none_and_int_types(tmp_path):
    _run_2rank(_row_gather_worker, str(tmp_path / 'gloo'))


@pytest.mark.parametrize('bad_position', ['optional', 'valid'])
def test_scalar_gather_falls_back_when_any_rank_requests_object_path(tmp_path, bad_position):
    _run_2rank(_fallback_worker, str(tmp_path / f'gloo-{bad_position}'), bad_position)


@pytest.mark.parametrize('mode', ['nan', 'sum_loss'])
def test_loss_metric_calculate_uses_scalar_gather(tmp_path, mode):
    _run_2rank(_calculate_worker, str(tmp_path / f'gloo-{mode}'), mode)


def test_dpo_scalar_schema_round_trips_bool_and_int(tmp_path):
    _run_2rank(_dpo_gather_worker, str(tmp_path / 'gloo'))


def test_scalar_field_encoding_rejects_non_integral_ints():
    assert LossMetric._encode_scalar_field(2.0, 'int') == (2.0, 1, True)
    assert LossMetric._encode_scalar_field(2.5, 'int')[2] is False

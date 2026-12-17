# Copyright (c) ModelScope Contributors. All rights reserved.
from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import pytest
import torch

from twinkle.loss import CrossEntropyLoss, GRPOLoss
from twinkle.loss.clip_cov import ClipCovLoss
from twinkle.loss.geo_mean import GeoMeanLoss
from twinkle.loss.grpo import BNPOLoss, CISPOLoss, DRGRPOLoss, PPOLoss, REALLoss
from twinkle.loss.kl_cov import KLCovLoss
from twinkle.loss.liger_fused_linear_grpo import LigerFusedLinearGRPOLoss
from twinkle.loss.opsd import OPSDLoss
from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.processor import InputProcessor


class TrainingHarness:
    _forward_backward_single = TransformersModel._forward_backward_single
    _forward_backward_micro_batch = TransformersModel._forward_backward_micro_batch
    _forward_backward_micro_batches = TransformersModel._forward_backward_micro_batches
    _build_micro_batch_plan = TransformersModel._build_micro_batch_plan
    _global_loss_normalizer = TransformersModel._global_loss_normalizer
    _global_streaming_units = TransformersModel._global_streaming_units
    _scale_pending_gradients = TransformersModel._scale_pending_gradients
    _streaming_unsupported_reason = TransformersModel._streaming_unsupported_reason
    _check_pending_grad_scale = TransformersModel._check_pending_grad_scale
    _record_pending_grad_scale = TransformersModel._record_pending_grad_scale
    # ``_rollout_features`` is a ``staticmethod`` on ``TrainableModel``; re-wrap it or a bare
    # assignment binds ``self`` into the ``inputs`` parameter.
    _rollout_features = staticmethod(TransformersModel._rollout_features)
    # Also a ``staticmethod`` collaborator of ``forward_backward``; re-wrap to keep ``self``
    # out of ``kwargs``.
    resolve_output_frame_request = staticmethod(TransformersModel.resolve_output_frame_request)
    # Also a ``staticmethod`` collaborator; re-wrap so ``self`` is not bound into ``outputs``.
    _detach_outputs = staticmethod(TransformersModel._detach_outputs)
    _not_encoded = staticmethod(lambda _: False)

    def __init__(self, loss):
        self.weight = torch.nn.Parameter(torch.tensor(.12, dtype=torch.float64))
        group = BaseOptimizerGroup(loss_instance=loss, train_status=TrainStatus())
        group.processor = InputProcessor(padding_free=False)
        group.optimizer = torch.optim.SGD([self.weight], lr=0.01)
        group.scaler = None
        group._ensure_dp_group = lambda: None
        self.optimizer_group = {'default': group}
        self.device_mesh = None
        self.mixed_precision = 'bf16'
        self.sync_enabled = True
        self.calls = []
        self.model = SimpleNamespace(no_sync=self.no_sync, training=True)
        # The harness drives the update itself (owns_update_step=False); a strategy owning the
        # step would route backward through engine_backward and bypass no_sync bookkeeping.
        self.strategy = SimpleNamespace(owns_update_step=lambda: False)
        self.calculate_loss = MethodType(TransformersModel.calculate_loss.__wrapped__, self)
        self.backward = MethodType(TransformersModel.backward.__wrapped__, self)
        self.cancel_streaming_update = MethodType(TransformersModel.cancel_streaming_update.__wrapped__, self)

    def _get_default_group(self):
        return 'default'

    def _get_trainable_parameters(self, adapter_name=None):
        return {'weight': self.weight}

    @contextmanager
    def no_sync(self):
        previous = self.sync_enabled
        self.sync_enabled = False
        try:
            yield
        finally:
            self.sync_enabled = previous

    def token_logps(self, coefficients):
        return self.weight * coefficients

    def forward(self, *, inputs, **kwargs):
        self.calls.append(([row['input_ids'][0] for row in inputs], self.sync_enabled))
        width = max(len(row['labels']) for row in inputs)
        labels = torch.tensor([row['labels'] + [-100] * (width - len(row['labels'])) for row in inputs])
        coefficients = torch.tensor([row['coefficients'] + [0.] * (width - len(row['labels']))
                                     for row in inputs], dtype=torch.float64)
        status = self.optimizer_group['default'].train_status
        status.inputs = {'labels': labels}
        if any('completion_mask' in row for row in inputs):
            status.inputs['completion_mask'] = torch.tensor([
                row.get('completion_mask', [1] * len(row['labels'])) + [0] * (width - len(row['labels']))
                for row in inputs
            ], dtype=torch.long)
        status.outputs = {'logps': self.token_logps(coefficients)}
        status.loss_value = 0.
        return dict(status.outputs)

    def run(self, inputs, **kwargs):
        return TransformersModel.forward_backward.__wrapped__(self, inputs=inputs, **kwargs)

    def normalized_gradient(self):
        normalizer = self.optimizer_group['default'].train_status.num_tokens
        return self.weight.grad / max(float(normalizer), 1e-30)


def data():
    return [{'input_ids': [index] * length, 'labels': [1] * length,
             'coefficients': [.1 * (index + 1) * (position + 1) for position in range(length)]}
            for index, length in enumerate([1, 2, 5, 7, 3, 9, 4, 6])]


@pytest.mark.parametrize('count', [8, 6])
@pytest.mark.parametrize('loss_factory', [GRPOLoss, CISPOLoss,
                                        lambda: BNPOLoss(token_mean_scope='micro'),
                                        lambda: BNPOLoss(token_mean_scope='global')])
def test_internal_fixed_micro_batches_follow_the_loss_reduction(count, loss_factory):
    rows = data()[:count]
    baseline, internal = TrainingHarness(loss_factory()), TrainingHarness(loss_factory())
    kwargs = {'advantages': [1., -.5, .7, -1.2, .4, -.3, .9, -.8][:count],
              'old_logps': [[0.] * len(row['labels']) for row in rows]}
    # CISPO weights micro objectives by valid tokens, matching the whole-batch
    # token mean. GRPO/BNPO retain their existing accumulation definitions.
    stride = count if isinstance(baseline.optimizer_group['default'].loss_instance, CISPOLoss) else 2
    for lo in range(0, count, stride):
        baseline.run(rows[lo:lo + stride], **{key: value[lo:lo + stride] for key, value in kwargs.items()})
    internal.run(rows, micro_batch_size=2, **kwargs)
    torch.testing.assert_close(internal.normalized_gradient(), baseline.normalized_gradient())
    assert internal.optimizer_group['default'].cur_step == 1
    assert internal.calls == [(list(range(lo, lo + 2)), lo + 2 == count) for lo in range(0, count, 2)]


def test_partitioned_gradients_do_not_enter_the_unsupported_zero_no_sync():
    model = TrainingHarness(GRPOLoss())
    model.model.zero_optimization_partition_gradients = lambda: True

    def unsupported():
        raise AssertionError('ZeRO-2/3 must not enter no_sync')

    model.model.no_sync = unsupported
    rows = data()[:4]
    model.run(rows, micro_batch_size=2, advantages=[1.] * 4,
              old_logps=[[0.] * len(row['labels']) for row in rows])
    assert model.weight.grad is not None


def test_global_bnpo_normalizer_counts_only_completion_tokens():
    inputs = [{'labels': [-100, 1, 2, 3], 'completion_mask': [0, 1, 0, 1]}]
    assert BNPOLoss(token_mean_scope='global').batch_normalizer(inputs) == 2
    assert BNPOLoss(token_mean_scope='micro').batch_normalizer(inputs) is None


def test_streaming_normalizer_exposes_the_objective_denominator():
    rows = data()[:4]
    assert GRPOLoss().streaming_normalizer(rows) == (4.0, 4.0)
    expected_tokens = float(sum(len(row['labels']) for row in rows))
    assert CISPOLoss().streaming_normalizer(rows) == (expected_tokens, expected_tokens)
    with_mask = [{**row, 'completion_mask': [1] + [0] * (len(row['labels']) - 1)} for row in rows]
    masked_tokens = float(sum(sum(row['completion_mask']) for row in with_mask))
    assert CISPOLoss().streaming_normalizer(with_mask) == (masked_tokens, masked_tokens)
    assert BNPOLoss(token_mean_scope='global').streaming_normalizer(rows) == (
        expected_tokens,
        1.0,
    )
    assert DRGRPOLoss(max_completion_length=1024).streaming_normalizer(rows) == (4096.0, 4096.0)
    assert REALLoss(num_generations=2).streaming_normalizer(rows) == (2.0, 2.0)
    assert OPSDLoss().streaming_normalizer(rows) == (expected_tokens, expected_tokens)


def test_streaming_capability_is_explicit_for_unsafe_losses():
    rows = data()[:4]
    assert GRPOLoss().supports_streaming
    assert BNPOLoss(token_mean_scope='global').supports_streaming
    assert not BNPOLoss(token_mean_scope='micro').supports_streaming
    assert not ClipCovLoss().supports_streaming
    assert not KLCovLoss().supports_streaming
    assert not LigerFusedLinearGRPOLoss().supports_streaming
    assert not REALLoss(beta=0.1, num_generations=2).supports_streaming
    assert not GeoMeanLoss(beta=0.1).supports_streaming
    assert not GRPOLoss(top_entropy_quantile=0.5).supports_streaming
    assert not GRPOLoss(sdar_loss_coef=0.1).supports_streaming
    assert not PPOLoss(loss_agg_mode='token-mean', delta=2.0).supports_streaming
    for loss in (
        BNPOLoss(token_mean_scope='micro'),
        ClipCovLoss(),
        KLCovLoss(),
        LigerFusedLinearGRPOLoss(),
    ):
        with pytest.raises((NotImplementedError, ValueError), match='.'):
            loss.streaming_normalizer(rows)


@pytest.mark.parametrize('loss_factory', [GRPOLoss, CISPOLoss, OPSDLoss])
@pytest.mark.parametrize('micro_batch_size', [None, 2])
def test_external_streaming_chunks_match_whole_batch_gradient(loss_factory, micro_batch_size, monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:6]
    kwargs = {
        'advantages': [1., -.5, .7, -1.2, .4, -.3],
        'old_logps': [[0.] * len(row['labels']) for row in rows],
    }
    if loss_factory is OPSDLoss:
        kwargs['teacher_logps'] = [[.1] * len(row['labels']) for row in rows]
    baseline, streaming = TrainingHarness(loss_factory()), TrainingHarness(loss_factory())

    baseline_output = baseline.run(rows, **kwargs)
    micro = {} if micro_batch_size is None else {'micro_batch_size': micro_batch_size}
    streaming.run(
        rows[:2],
        streaming=True,
        finalize_gradients=False,
        **micro,
        **{key: value[:2] for key, value in kwargs.items()},
    )
    streaming.run(
        rows[2:5],
        streaming=True,
        finalize_gradients=False,
        **micro,
        **{key: value[2:5] for key, value in kwargs.items()},
    )
    streaming.run(
        rows[5:],
        streaming=True,
        finalize_gradients=True,
        **micro,
        **{key: value[5:] for key, value in kwargs.items()},
    )

    assert streaming.optimizer_group['default'].cur_step == 1
    assert float(streaming.optimizer_group['default'].train_status.outputs['loss']) == pytest.approx(
        float(baseline_output['loss']))
    torch.testing.assert_close(streaming.weight.grad, baseline.weight.grad)


def test_streaming_cispo_uses_the_completion_mask_for_token_normalization(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:4]
    rows[1] = {**rows[1], 'completion_mask': [1, 0]}
    rows[3] = {**rows[3], 'completion_mask': [1, 1, 0, 0, 1, 0, 0]}
    kwargs = {
        'advantages': [1., -.5, .7, -1.2],
        'old_logps': [[0.] * len(row['labels']) for row in rows],
    }
    baseline, streaming = TrainingHarness(CISPOLoss()), TrainingHarness(CISPOLoss())
    baseline.run(rows, **kwargs)
    streaming.run(rows[:2], streaming=True, finalize_gradients=False,
                  **{key: value[:2] for key, value in kwargs.items()})
    streaming.run(rows[2:], streaming=True, finalize_gradients=True,
                  **{key: value[2:] for key, value in kwargs.items()})
    torch.testing.assert_close(streaming.weight.grad, baseline.weight.grad)


def test_cancel_streaming_update_discards_partial_gradients(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:2]
    model = TrainingHarness(GRPOLoss())
    model.run(
        rows,
        streaming=True,
        finalize_gradients=False,
        advantages=[1., -1.],
        old_logps=[[0.] * len(row['labels']) for row in rows],
    )
    assert model.weight.grad is not None
    assert model.optimizer_group['default'].pending_backward is True
    model.cancel_streaming_update()
    assert model.weight.grad is None
    assert model.optimizer_group['default'].pending_backward is False
    assert model.optimizer_group['default'].pending_units == 0.0


def test_streaming_supports_loss_weight(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:4]
    kwargs = {
        'advantages': [1., -.5, .7, -1.2],
        'old_logps': [[0.] * len(row['labels']) for row in rows],
        'loss_weight': 0.35,
    }
    baseline, streaming = TrainingHarness(GRPOLoss()), TrainingHarness(GRPOLoss())
    expected = baseline.run(rows, **kwargs)
    streaming.run(rows[:2], streaming=True, finalize_gradients=False,
                  **{key: value[:2] if isinstance(value, list) else value for key, value in kwargs.items()})
    streaming.run(rows[2:], streaming=True, finalize_gradients=True,
                  **{key: value[2:] if isinstance(value, list) else value for key, value in kwargs.items()})
    assert float(streaming.optimizer_group['default'].train_status.outputs['loss']) == pytest.approx(
        float(expected['loss']))
    torch.testing.assert_close(streaming.weight.grad, baseline.weight.grad)


def test_streaming_rejects_external_gradient_accumulation(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    model = TrainingHarness(GRPOLoss())
    model.optimizer_group['default'].gradient_accumulation_steps = 2
    rows = data()[:2]
    with pytest.raises(ValueError, match='gradient_accumulation_steps=1'):
        model.run(rows, streaming=True, finalize_gradients=True,
                  advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows])
    model.optimizer_group['default'].gradient_accumulation_steps = 1
    with pytest.raises(ValueError, match='gradient_accumulation_steps=1'):
        model.run(rows, streaming=True, finalize_gradients=True, gradient_accumulation_steps=2,
                  advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows])


def test_streaming_rejects_loss_key_changes(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    model = TrainingHarness(GRPOLoss())
    group = model.optimizer_group['default']
    group.loss_instance = None
    group.loss_registry = {'a': GRPOLoss(), 'b': GRPOLoss()}
    rows = data()[:4]
    model.run(rows[:2], streaming=True, finalize_gradients=False, loss_key='a',
              advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows[:2]])
    with pytest.raises(ValueError, match='loss_key'):
        model.run(rows[2:], streaming=True, finalize_gradients=True, loss_key='b',
                  advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows[2:]])


def test_streaming_rejects_loss_weight_changes(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    model = TrainingHarness(GRPOLoss())
    rows = data()[:4]
    model.run(rows[:2], streaming=True, finalize_gradients=False, loss_weight=0.5,
              advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows[:2]])
    with pytest.raises(ValueError, match='loss_weight'):
        model.run(rows[2:], streaming=True, finalize_gradients=True, loss_weight=1.0,
                  advantages=[1., -1.], old_logps=[[0.] * len(row['labels']) for row in rows[2:]])


def test_zero_token_streaming_chunk_keeps_the_update_valid(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:4]
    rows[0] = {**rows[0], 'labels': [-100] * len(rows[0]['labels'])}
    rows[1] = {**rows[1], 'labels': [-100] * len(rows[1]['labels'])}
    kwargs = {
        'advantages': [1., -.5, .7, -1.2],
        'old_logps': [[0.] * len(row['labels']) for row in rows],
    }
    baseline, streaming = TrainingHarness(CISPOLoss()), TrainingHarness(CISPOLoss())
    expected = baseline.run(rows, **kwargs)
    streaming.run(rows[:2], streaming=True, finalize_gradients=False,
                  **{key: value[:2] for key, value in kwargs.items()})
    streaming.run(rows[2:], streaming=True, finalize_gradients=True,
                  **{key: value[2:] for key, value in kwargs.items()})
    assert float(streaming.optimizer_group['default'].train_status.outputs['loss']) == pytest.approx(
        float(expected['loss']))
    torch.testing.assert_close(streaming.weight.grad, baseline.weight.grad)


def test_scale_pending_gradients_only_touches_the_selected_adapter():
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    left.grad = torch.tensor(3.0)
    right.grad = torch.tensor(5.0)
    dummy = SimpleNamespace(
        _get_trainable_parameters=lambda adapter: {'left': left} if adapter == 'left' else {'right': right})
    TransformersModel._scale_pending_gradients(dummy, 'left', 0.5)
    assert left.grad.item() == pytest.approx(1.5)
    assert right.grad.item() == pytest.approx(5.0)


@pytest.mark.parametrize('algorithm', ['ffd', 'kk'])
@pytest.mark.parametrize('factory', [GRPOLoss, CISPOLoss, lambda: BNPOLoss(token_mean_scope='global')])
def test_dynamic_update_matches_the_whole_batch_without_extra_return_metadata(algorithm, factory):
    rows = data()
    kwargs = {'advantages': [1., -.5, .7, -1.2, .4, -.3, .9, -.8],
              'old_logps': [[0.] * len(row['labels']) for row in rows]}
    baseline, dynamic = TrainingHarness(factory()), TrainingHarness(factory())
    baseline.run(rows, **kwargs)
    dynamic.run(rows, micro_batch_size=4, dynamic_batching=True,
                max_tokens_per_micro_batch=10, packing_algorithm=algorithm, **kwargs)
    assert len(dynamic.calls) > 2
    assert sorted(index for ids, _ in dynamic.calls for index in ids) == list(range(8))
    assert [sync for _, sync in dynamic.calls] == [False] * (len(dynamic.calls) - 1) + [True]
    assert dynamic.optimizer_group['default'].cur_step == 1
    torch.testing.assert_close(dynamic.normalized_gradient(), baseline.normalized_gradient())


def test_chord_finalization_keeps_the_original_return_format(monkeypatch):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    model = TrainingHarness(GRPOLoss())
    rows = data()[:4]
    kwargs = {'advantages': [1.] * 4, 'old_logps': [[0.] * len(row['labels']) for row in rows]}
    first = model.run(rows, micro_batch_size=2, finalize_gradients=False, **kwargs)
    last = model.run(rows, micro_batch_size=2, finalize_gradients=True, **kwargs)
    assert set(first) == {'loss', 'logps'}
    assert set(last) == {'loss'}


@pytest.mark.parametrize('loss_factory', [GRPOLoss, CISPOLoss,
                                        lambda: BNPOLoss(token_mean_scope='global')])
def test_chord_normalizes_both_objectives_once(monkeypatch, loss_factory):
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    rows = data()[:4]
    sft_rows = data()[:6]
    model = TrainingHarness(loss_factory())
    group = model.optimizer_group['default']
    group.loss_registry = {'grpo': loss_factory(), 'sft': CrossEntropyLoss(reduction='sum')}
    kwargs = {'advantages': [1., -.5, .7, -1.2],
              'old_logps': [[0.] * len(row['labels']) for row in rows]}
    model.run(rows, micro_batch_size=2,
              loss_key='grpo', loss_weight=.7, finalize_gradients=False, **kwargs)
    assert group.cur_step == 0
    model.run(sft_rows, micro_batch_size=3,
              loss_key='sft', loss_weight=.3, finalize_gradients=True)
    assert group.cur_step == 1
    oracle, terms = TrainingHarness(GRPOLoss()), []
    for lo in (0, 2):
        output = oracle.forward(inputs=rows[lo:lo + 2])
        inputs = oracle.optimizer_group['default'].train_status.inputs
        terms.append(loss_factory()(inputs, output, **{k: v[lo:lo + 2] for k, v in kwargs.items()})['loss'])
    output = oracle.forward(inputs=sft_rows)
    inputs = oracle.optimizer_group['default'].train_status.inputs
    sft = CrossEntropyLoss(reduction='mean')(inputs, output)['loss']
    if isinstance(group.loss_registry['grpo'], CISPOLoss):
        output = oracle.forward(inputs=rows)
        inputs = oracle.optimizer_group['default'].train_status.inputs
        rl_loss = loss_factory()(inputs, output, **kwargs)['loss']
    elif getattr(loss_factory(), 'reduction', 'mean') == 'sum':
        rl_loss = torch.stack(terms).sum() / sum(len(row['labels']) for row in rows)
    else:
        rl_loss = torch.stack(terms).mean()
    (.7 * rl_loss + .3 * sft).backward()
    torch.testing.assert_close(model.normalized_gradient(), oracle.weight.grad)


class ScalarPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.12, dtype=torch.float64))

    def forward(self, coefficients):
        return self.weight * coefficients


def _distributed_worker(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        class DistributedHarness(TrainingHarness):
            def token_logps(self, coefficients):
                return self.model(coefficients)

        for loss_factory in (GRPOLoss, CISPOLoss):
            model = DistributedHarness(loss_factory())
            model.model = DistributedDataParallel(ScalarPolicy())
            model.weight = model.model.module.weight
            model.device_mesh = SimpleNamespace(_get_dp_fsdp_world_size=lambda: 2)
            group = model.optimizer_group['default']
            group._dp_group = dist.group.WORLD
            reductions = {'count': 0}

            def hook(state, bucket):
                state['count'] += 1
                return allreduce_hook(dist.group.WORLD, bucket)

            model.model.register_comm_hook(reductions, hook)
            rows = data() * 2
            advantages = [1., -.5, .7, -1.2, .4, -.3, .9, -.8] * 2
            local = rows[rank * 8:(rank + 1) * 8]
            model.run(local, micro_batch_size=2,
                      advantages=advantages[rank * 8:(rank + 1) * 8],
                      old_logps=[[0.] * len(row['labels']) for row in local])
            normalizer = torch.tensor(group.train_status.num_tokens, dtype=torch.float64)
            dist.all_reduce(normalizer)
            oracle = TrainingHarness(loss_factory())
            stride = len(local) if loss_factory is CISPOLoss else 2
            for start in range(0, len(rows), stride):
                block = rows[start:start + stride]
                oracle.run(block, advantages=advantages[start:start + stride],
                           old_logps=[[0.] * len(row['labels']) for row in block])
            torch.testing.assert_close(model.weight.grad / normalizer, oracle.normalized_gradient())
            assert reductions['count'] == 1
    finally:
        dist.destroy_process_group()


def test_two_dp_ranks_synchronize_once_and_match_the_explicit_gradient(tmp_path):
    torch.multiprocessing.spawn(_distributed_worker, args=(str(tmp_path / 'gloo'),), nprocs=2, join=True)

# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
from types import SimpleNamespace

import pytest
import torch
from twinkle.loss import CrossEntropyLoss
from twinkle.loss.dpo import DPOLoss
from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.optimizer_group import BaseOptimizerGroup
from twinkle.model.reference import ReferenceLogpsMixin
from twinkle.model.transformers.transformers import OptimizerGroup, TransformersModel
from twinkle.processor import InputProcessor, PrecollatedBatch


def _dp_sample_scale_worker(rank, init_file, output_dir):
    import json

    import torch.distributed as dist

    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        count = 4 if rank == 0 else 2
        inputs = [PrecollatedBatch(__precollated__=True, __sample_count__=count)]
        scales = sample_mean_micro_batch_scales(inputs, DPOLoss(reference_free=True), [[0]], dist.group.WORLD)
        with open(f'{output_dir}/rank{rank}.json', 'w') as handle:
            json.dump([float(scale) for scale in scales], handle)
    finally:
        dist.destroy_process_group()


def test_transformers_forward_backward_runs_shared_reference_before_policy():
    class ModelHarness(ReferenceLogpsMixin):
        # Borrowed collaborators are ``staticmethod``s on ``TrainableModel``; re-wrap them or a
        # bare assignment binds ``self`` into the first parameter.
        _rollout_features = staticmethod(TransformersModel._rollout_features)
        resolve_output_frame_request = staticmethod(TransformersModel.resolve_output_frame_request)
        _detach_outputs = staticmethod(TransformersModel._detach_outputs)
        _capture_response_rows = staticmethod(TransformersModel._capture_response_rows)
        # The loop drives the update here rather than an engine, which is the path under test.
        strategy = SimpleNamespace(owns_update_step=lambda: False)

        _forward_backward_single = TransformersModel._forward_backward_single
        _forward_backward_micro_batch = TransformersModel._forward_backward_micro_batch
        _not_encoded = staticmethod(lambda inputs: False)

        def _get_default_group(self):
            return 'adapter'

        def __init__(self):
            self.calls = []
            self.loss_kwargs = {}
            self.ref_logps = object()
            self.reference_kwargs = {}
            self.optimizer_group = {'adapter': BaseOptimizerGroup(
                loss_registry={'score': CrossEntropyLoss()},
                train_status=SimpleNamespace(loss_value=None, num_tokens=0.0),
            )}

        def forward_only(self, *, inputs, disable_lora, **kwargs):
            self.calls.append(('reference', disable_lora))
            self.reference_kwargs = kwargs
            return {'logps': self.ref_logps}

        def forward(self, *, inputs, **_kwargs):
            self.calls.append(('forward', inputs))
            return {}

        def calculate_loss(self, **kwargs):
            self.calls.append(('loss', None))
            self.loss_kwargs = kwargs
            self.optimizer_group['adapter'].train_status.loss_value = 2.0
            self.optimizer_group['adapter'].train_status.num_tokens += 1.0
            return 2.0

        def backward(self, **_kwargs):
            self.calls.append(('backward', None))

    model = ModelHarness()
    outputs = TransformersModel.forward_backward.__wrapped__(
        model,
        inputs=[{'input_ids': [1, 2]}],
        compute_reference=True,
        task='seq_cls',
        loss_key='score',
    )

    assert [name for name, _ in model.calls] == ['reference', 'forward', 'loss', 'backward']
    assert outputs['loss'] == 2.0
    assert model.calls[0][1] is True
    assert model.loss_kwargs['ref_logps'] is model.ref_logps
    assert model.reference_kwargs['task'] == 'seq_cls'
    assert model.reference_kwargs['loss_key'] == 'score'


def test_precollated_batches_remain_indivisible_micro_batches():
    inputs = [
        PrecollatedBatch(input_ids=[1, 2], labels=[-100, 2], __sample_count__=2),
        {
            'input_ids': [3],
            'labels': [3],
            PrecollatedBatch.marker: True,
            PrecollatedBatch.sample_count_key: 1,
        },
    ]
    optimizer_config = OptimizerGroup(loss_instance=DPOLoss(reference_free=True), processor=InputProcessor())
    seen = []

    class Harness:
        _forward_backward_single = TransformersModel._forward_backward_single
        _build_micro_batch_plan = TransformersModel._build_micro_batch_plan
        _forward_backward_micro_batches = TransformersModel._forward_backward_micro_batches
        _not_encoded = staticmethod(lambda inputs: False)

        def __init__(self):
            self.optimizer_group = {None: optimizer_config}

        def _get_default_group(self):
            return None

        def _forward_backward_micro_batch(self, *, inputs, **kwargs):
            seen.append(inputs)
            return {'loss': kwargs['loss_scale']}

    outputs = Harness()._forward_backward_single(
        inputs=inputs,
        loss_key=None,
        loss_weight=1.0,
        normalize_globally=False,
        sync_gradients=True,
        increment_step=True,
        micro_batch_size=None,
    )

    assert seen == [[inputs[0]], [inputs[1]]]
    assert outputs['loss'] == 1.0


@pytest.mark.parametrize('model_cls', [TransformersModel, MegatronModel])
@pytest.mark.parametrize('pending', [False, True])
def test_precollated_preference_rejection_preserves_transaction_state(model_cls, pending):
    group = BaseOptimizerGroup(loss_instance=DPOLoss(reference_free=True), pending_backward=pending)
    model = SimpleNamespace(
        optimizer_group={None: group},
        _get_default_group=lambda: None,
        _rollout_features=lambda inputs, kwargs, lift: (inputs, kwargs),
        resolve_output_frame_request=lambda kwargs: (None, None, None),
        _lazy_wrap_model=lambda: None,
        _lazy_finish_param_config=lambda: None,
        _not_encoded=lambda inputs: False,
        strategy=SimpleNamespace(ddp_config={}, uses_fsdp=lambda config: False),
    )
    inputs = [PrecollatedBatch(input_ids=[1], labels=[1], __sample_count__=1)]

    kwargs = {'forward_only': False} if model_cls is MegatronModel else {}
    with pytest.raises(NotImplementedError, match='single-RPC'):
        inspect.unwrap(model_cls.forward_backward)(model, inputs=inputs, finalize_gradients=pending, **kwargs)

    assert group.pending_backward is pending
    assert group.pending_failed is False


def test_precollated_preference_scales_use_global_dp_samples(monkeypatch):
    from twinkle.model import micro_batch
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    monkeypatch.setattr(micro_batch.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(
        micro_batch.dist, 'all_gather_object', lambda output, value, group: output.__setitem__(slice(None), [4, 2]))
    loss = DPOLoss(reference_free=True)
    inputs = [PrecollatedBatch(__precollated__=True, __sample_count__=4)]

    scales = sample_mean_micro_batch_scales(inputs, loss, [[0]], object())

    # DDP averages two ranks: 0.5 * (4/3 * loss0 + 2/3 * loss1) = (4*loss0 + 2*loss1) / 6.
    assert scales == [pytest.approx(4 / 3)]


def test_sample_mean_scales_match_global_samples_over_real_dp(tmp_path):
    import json

    import torch.multiprocessing as mp

    init_file = str(tmp_path / 'gloo-init')
    mp.spawn(_dp_sample_scale_worker, args=(init_file, str(tmp_path)), nprocs=2, join=True)
    scales = [json.loads((tmp_path / f'rank{rank}.json').read_text()) for rank in range(2)]

    assert scales == [[pytest.approx(4 / 3)], [pytest.approx(2 / 3)]]


def test_slice_loss_kwargs_unwraps_only_reference_logps():
    from twinkle.model.micro_batch import slice_loss_kwargs

    inputs = [PrecollatedBatch(__precollated__=True, __sample_count__=2)]
    ref = torch.ones(2, 1)
    sliced = slice_loss_kwargs(DPOLoss(reference_free=True), inputs, {'ref_logps': [ref], 'label': [True]}, [[0]])

    assert sliced[0]['ref_logps'] is ref
    assert sliced[0]['label'] == [True]


def test_sample_mean_scales_reject_zero_count_before_division():
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    loss = DPOLoss(reference_free=True)
    inputs = [PrecollatedBatch(__precollated__=True, __sample_count__=0)]
    with pytest.raises(ValueError, match='sample_count'):
        sample_mean_micro_batch_scales(inputs, loss, [[0]])


def test_precollated_transformers_defers_gdn_fields_to_actor():
    processor = InputProcessor(padding_free=True, framework='transformers')
    row = {'input_ids': [1, 2, 3, 4], 'labels': [1, 2, 3, 4], 'position_ids': [0, 1, 0, 1]}
    kwargs = {
        'hf_config': SimpleNamespace(_attn_implementation='flash_attention_2'),
        'gdn_padding_free_enabled': True,
        'enable_sp': False,
    }
    expected = processor([row], **kwargs)
    worker_batch = processor.precollate_rows([row])[0]
    assert 'cu_seq_lens_q' not in worker_batch

    batch = PrecollatedBatch(worker_batch, __precollated__=True)
    actual = processor([batch], **kwargs)

    for key in ('cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'):
        assert key in actual
        if torch.is_tensor(actual[key]):
            torch.testing.assert_close(actual[key], expected[key])
        else:
            assert actual[key] == expected[key]


def test_precollated_megatron_nonpacked_padding_matches_normal():
    processor = InputProcessor(framework='megatron', seq_align_to=8, padding_free=False)
    rows = [{
        'input_ids': [1, 2, 3],
        'labels': [1, 2, 3],
        'attention_mask': [1, 1, 1],
        'routed_experts': torch.ones(3, 2, 1),
    }, {
        'input_ids': [4, 5, 6, 7, 8],
        'labels': [4, 5, 6, 7, 8],
        'attention_mask': [1, 1, 1, 1, 1],
        'routed_experts': torch.ones(5, 2, 1),
    }]
    expected = processor(rows)[0]
    worker_batch = processor.precollate_rows(rows)[0]
    padding_batch = dict(worker_batch)

    processor.pad_cp_batch([padding_batch])
    assert padding_batch['attention_mask'].shape == (2, 1, 8, 8)
    actual = processor([PrecollatedBatch(worker_batch, __precollated__=True)])[0]

    assert actual.get('packed_seq_params') is None
    for key in ('input_ids', 'position_ids', 'routed_experts'):
        torch.testing.assert_close(actual[key], expected[key])


def test_precollated_megatron_defers_cp_padding_to_actor():
    worker = InputProcessor(framework='megatron', padding_free=True)
    rows = [{
        'input_ids': [1, 2, 3],
        'labels': [1, 2, 3],
    }, {
        'input_ids': [4, 5, 6, 7, 8],
        'labels': [4, 5, 6, 7, 8],
    }]
    batch = worker.precollate_rows(rows)[0]
    assert batch['input_ids'].shape[-1] == 8

    mesh = SimpleNamespace(cp_world_size=2, cp_rank=0, tp_world_size=1, sequence_parallel=False)
    actor = InputProcessor(framework='megatron', padding_free=True, device_mesh=mesh)
    actor.device_mesh = mesh
    batch = PrecollatedBatch(batch, __precollated__=True)
    actual = actor([batch])[0]

    assert actual['packed_seq_params'].cu_seqlens_q.tolist() == [0, 4, 12]
    assert actual['input_ids'].shape[-1] == 6
    torch.testing.assert_close(actual['labels'][0].cpu(), torch.tensor([1, -100, 4, 5, -100, -100]))

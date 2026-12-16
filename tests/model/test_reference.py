# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from twinkle.model import reference
from twinkle.processor import InputProcessor, PrecollatedBatch
from twinkle.processor.precollate import _move_packed_seq_params


@pytest.mark.parametrize(('pp_world_size', 'forward_only', 'expected_single'), [
    (0, False, True),
    (1, False, True),
    (2, False, False),
    (0, True, False),
])
def test_reference_merge_treats_unset_pipeline_size_as_one(monkeypatch, pp_world_size, forward_only,
                                                           expected_single):
    ref_logps = object()
    calls = []

    def compute_reference(*args, **kwargs):
        calls.append((args, kwargs))
        return ref_logps

    monkeypatch.setattr(reference, 'compute_reference_logps', compute_reference)
    model = SimpleNamespace(device_mesh=SimpleNamespace(pp_world_size=pp_world_size))
    kwargs = {'compute_reference': True}

    result = reference.resolve_reference_merge(model, [], kwargs, forward_only=forward_only)

    assert result is expected_single
    assert 'compute_reference' not in kwargs
    if expected_single:
        assert calls == []
        assert 'ref_logps' not in kwargs
    else:
        assert len(calls) == 1
        assert kwargs['ref_logps'] is ref_logps


def test_shared_reference_restores_precollated_micro_batch_boundaries():
    inputs = [
        PrecollatedBatch(__precollated__=True, __sample_count__=count) for count in (4, 2)
    ]

    class Model:

        def forward_only(self, **kwargs):
            return {'logps': torch.arange(6).reshape(6, 1)}

    logps = reference.compute_reference_logps(Model(), inputs)

    assert [tuple(item.shape) for item in logps] == [(4, 1), (2, 1)]
    torch.testing.assert_close(torch.cat(logps)[:, 0], torch.arange(6))


def test_precollate_records_sample_count():
    from twinkle.processor import is_precollated_batch, precollated_sample_counts

    processor = InputProcessor()
    batches = processor.precollate_rows([{'input_ids': [1]}, {'input_ids': [2]}])
    assert is_precollated_batch(batches[0])
    assert precollated_sample_counts(batches) == [2]
    with pytest.raises(ValueError, match='sample_count'):
        precollated_sample_counts([PrecollatedBatch(__precollated__=True)])


@pytest.mark.parametrize('counts', [(None, None), (1, 1)])
def test_reference_rejects_invalid_precollated_sample_counts(counts):
    inputs = [
        PrecollatedBatch(__precollated__=True, **({} if count is None else {'__sample_count__': count}))
        for count in counts
    ]

    class Model:
        def forward_only(self, **kwargs):
            return {'logps': torch.arange(6).reshape(6, 1)}

    with pytest.raises(ValueError, match='sample_count'):
        reference.compute_reference_logps(Model(), inputs)


def test_reference_forward_isolates_mutated_model_kwargs(monkeypatch):
    class MutatingModel(nn.Module):

        def forward(self, position_ids):
            position_ids.add_(1)
            self.seen = position_ids
            return torch.zeros(1)

    model = MutatingModel()
    position_ids = torch.tensor([1, 2])
    sentinel = object()
    monkeypatch.setattr(reference, 'reference_logps_from_output', lambda *args, **kwargs: sentinel)

    output = reference.run_reference_forward(
        model, model, {'position_ids': position_ids}, labels=torch.ones(1, 2), batch=None, processor=None)

    assert output is sentinel
    torch.testing.assert_close(position_ids, torch.tensor([1, 2]))
    torch.testing.assert_close(model.seen, torch.tensor([2, 3]))


def test_reference_logps_unpack_packed_sequences():
    processor = InputProcessor.__new__(InputProcessor)
    processor.device_mesh = SimpleNamespace(cp_world_size=1)
    labels = torch.tensor([[1, 2, -100, 3, -100]])
    position_ids = torch.tensor([[0, 1, 2, 0, 1]])
    batch = {
        'labels': labels,
        'position_ids': position_ids,
        'packed_seq_params': SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 5])),
    }
    logits = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
    original_labels = labels.clone()
    original_position_ids = position_ids.clone()

    logps = reference.reference_logps_from_output(logits, labels, batch, processor)

    def expected_logps(logits, labels):
        masked = labels.clone()
        masked[masked == -100] = 0
        return reference.selective_log_softmax(logits, masked).squeeze(0)

    expected = torch.stack([
        expected_logps(logits[:, :3], labels[:, :3]),
        torch.cat([expected_logps(logits[:, 3:], labels[:, 3:]), torch.zeros(1)]),
    ])
    torch.testing.assert_close(logps, expected)
    torch.testing.assert_close(batch['labels'], original_labels)
    torch.testing.assert_close(batch['position_ids'], original_position_ids)


def test_input_processor_processes_multiple_precollated_batches(monkeypatch):
    processor = InputProcessor.__new__(InputProcessor)
    processor.framework = 'megatron'
    monkeypatch.setattr(processor, '_finish_precollated', lambda inputs, **kwargs: inputs)
    batches = [
        PrecollatedBatch({'input_ids': [index]}, __precollated__=True, __sample_count__=1) for index in range(2)
    ]

    outputs = processor(batches)

    assert outputs == [{'input_ids': [0]}, {'input_ids': [1]}]


def test_move_packed_seq_params_moves_all_tensor_fields():
    from megatron.core.packed_seq_params import PackedSeqParams

    packed = PackedSeqParams(
        cu_seqlens_q=torch.tensor([0, 2]),
        cu_seqlens_kv=torch.tensor([0, 2]),
        cu_seqlens_q_padded=torch.tensor([0, 2]),
        cu_seqlens_kv_padded=torch.tensor([0, 2]),
        seq_idx=torch.tensor([[0, 0]]),
    )

    moved = _move_packed_seq_params(packed, 'meta')

    for name in ('cu_seqlens_q', 'cu_seqlens_kv', 'cu_seqlens_q_padded', 'cu_seqlens_kv_padded', 'seq_idx'):
        assert getattr(moved, name).device.type == 'meta'


def test_move_packed_seq_params_accepts_the_local_fallback_shape():
    from twinkle.processor.base import PackedSeqParams

    packed = PackedSeqParams(cu_seqlens_q=torch.tensor([0, 2]), total_tokens=2)
    moved = _move_packed_seq_params(packed, 'meta')

    assert moved.cu_seqlens_q.device.type == 'meta'


def test_reference_requires_the_complete_device_mesh_layout():
    from twinkle import DeviceMesh

    policy = DeviceMesh.from_sizes(world_size=2, dp_size=2)
    assert reference._same_device_mesh(policy, policy)
    different = DeviceMesh.from_sizes(world_size=2, dp_size=2, sequence_parallel=True)
    assert not reference._same_device_mesh(policy, different)
    assert not reference._same_device_mesh(policy, None)


def test_transformers_forward_only_merges_reference_before_policy(monkeypatch):
    from twinkle.model.transformers import TransformersModel

    sentinel = object()
    captured = {}
    monkeypatch.setattr(reference, 'compute_reference_logps', lambda *args, **kwargs: sentinel)

    class Model:

        optimizer_group = {'adapter': object()}
        _capture_response_rows = staticmethod(lambda inputs: None)
        _rollout_features = staticmethod(lambda inputs, kwargs, lift=False: (inputs, kwargs))
        resolve_output_frame_request = staticmethod(lambda kwargs: (None, None, None))
        _get_default_group = staticmethod(lambda: 'adapter')
        _prepare_forward_only_inputs = staticmethod(lambda inputs, optimizer_config: inputs)

        @staticmethod
        def _forward_only_single(*, inputs, optimizer_config, **kwargs):
            captured.update(kwargs)
            return {'logps': torch.zeros(1, 1)}

    model = Model()
    TransformersModel.forward_only.__wrapped__(model, inputs=[{'input_ids': torch.ones(1)}], compute_reference=True)

    assert captured['ref_logps'] is sentinel
    assert 'compute_reference' not in captured


def test_transformers_eval_loss_reads_cached_reference_logps():
    from twinkle.loss import Loss as BaseLoss
    from twinkle.model.transformers import TransformersModel

    sentinel = object()
    seen = {}

    class Loss(BaseLoss):

        def __call__(self, inputs, outputs, **kwargs):
            seen.update(kwargs)
            return {'loss': torch.tensor(0.0), 'num_tokens': 0}

    status = SimpleNamespace(
        inputs={'labels': torch.ones(1, 1)},
        outputs={'logps': torch.zeros(1, 1)},
        forward_kwargs={'ref_logps': sentinel},
        loss_value=0.0,
        num_tokens=0.0,
        loss_reduction=None,
    )
    group = SimpleNamespace(
        last_forward_training=False, eval_status=status, train_status=None, get_loss=lambda loss_key: Loss())
    model = SimpleNamespace(
        optimizer_group={'adapter': group}, device_mesh=None, model=SimpleNamespace(training=False))
    model._get_default_group = lambda: 'adapter'

    TransformersModel.calculate_loss.__wrapped__(model, adapter_name='adapter')

    assert seen['ref_logps'] is sentinel

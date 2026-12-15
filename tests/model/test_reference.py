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
    if expected_single or forward_only:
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
    processor = InputProcessor()
    batch = processor.precollate_rows([{'input_ids': [1]}, {'input_ids': [2]}])[0]
    assert batch[PrecollatedBatch.sample_count_key] == 2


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
        model, model, {'position_ids': position_ids}, labels=None, batch=None, processor=None)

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

# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from twinkle.processor import InputProcessor, PrecollatedBatch
from twinkle.processor.precollate import _move_packed_seq_params
from twinkle.utils import selective_log_softmax, token_logps_from_logits


def test_token_logps_from_logits_masks_labels_and_applies_temperature():
    labels = torch.tensor([[1, 2, -100]])
    logits = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5)
    expected_labels = labels.clone()
    expected_labels[labels == -100] = 0
    expected = selective_log_softmax(logits / 2.0, expected_labels)

    logps, entropies = token_logps_from_logits(logits, labels, temperature=2.0)

    torch.testing.assert_close(logps, expected)
    assert entropies is None


def test_precollate_records_sample_count():
    from twinkle.processor import is_precollated_batch, precollated_sample_counts

    processor = InputProcessor()
    batches = processor.precollate_rows([{'input_ids': [1]}, {'input_ids': [2]}])
    assert is_precollated_batch(batches[0])
    assert precollated_sample_counts(batches) == [2]
    with pytest.raises(ValueError, match='sample_count'):
        precollated_sample_counts([PrecollatedBatch(__precollated__=True)])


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

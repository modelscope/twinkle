# Copyright (c) ModelScope Contributors. All rights reserved.
"""The -1 padding sentinel must not reach a causal LM's arithmetic on position_ids."""
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.transformers.strategy.base import TransformerStrategyBase
from twinkle.model.transformers.transformers import TransformersModel


def _clamp(inputs):
    wrapper = SimpleNamespace()
    wrapper._clamp_padded_position_ids = TransformersModel._clamp_padded_position_ids.__get__(wrapper)
    return wrapper._clamp_padded_position_ids(inputs)


def _llama4_scale(position_ids, beta=0.1, original_max=16384):
    return 1 + beta * torch.log(1 + torch.floor(position_ids / original_max))


def test_padded_positions_no_longer_make_the_llama4_scale_infinite():
    # Ministral3 evaluates log(1 + floor(pos / original_max)); floor(-1 / 16384) == -1 -> log(0).
    pos = torch.tensor([[0, 1, 2, -1, -1], [0, 1, 2, 3, 4]])
    assert torch.isinf(_llama4_scale(pos)).any()

    inputs = {'position_ids': pos, 'attention_mask': torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])}
    out = _clamp(inputs)
    handed = out['position_ids']
    assert not torch.isinf(_llama4_scale(handed)).any()
    assert handed.min() == 0
    # Valid slots keep their real positions; only the padded tail moves.
    assert torch.equal(handed[0, :3], pos[0, :3])
    assert torch.equal(handed[1], pos[1])
    # The caller's dict still carries the sentinel that last-valid-token pooling keys off.
    assert inputs['position_ids'].min() == -1


def test_clean_batch_keeps_its_positions_and_the_callers_dict():
    # A multi-row batch is clamped without reading the data (no device sync), so it comes back as an
    # equal copy; a clean single row, where the data-dependent guard runs, is handed through as is.
    inputs = {'position_ids': torch.tensor([[0, 1, 2], [0, 1, 2]])}
    out = _clamp(inputs)
    assert torch.equal(out['position_ids'], inputs['position_ids'])
    assert out is not inputs
    single = {'position_ids': torch.tensor([[0, 1, 2]])}
    assert _clamp(single) is single


def test_left_padding_and_fully_padded_rows_are_clamped_too():
    pos = torch.tensor([[0, 1, 2], [-1, 0, 1], [-1, -1, -1]])
    inputs = {'position_ids': pos}
    handed = _clamp(inputs)['position_ids']
    assert handed.min() == 0
    assert torch.equal(handed[0], pos[0])
    assert torch.equal(handed[1, 1:], pos[1, 1:])
    assert inputs['position_ids'].min() == -1


def test_forward_hands_the_model_no_negative_positions():
    # Guards the CALL site: the direct tests above stay green if ``_forward_with_task_readout``
    # stopped routing through ``_clamp_padded_position_ids``. Reverse control: drop that call ->
    # the model sees the -1 again.
    class _Recorder:

        def __call__(self, **kwargs):
            self.kwargs = kwargs
            return {'logits': torch.zeros(1)}

    model = _Recorder()
    wrapper = SimpleNamespace(model=model)
    wrapper._strip_encoder_position_ids = TransformersModel._strip_encoder_position_ids.__get__(wrapper)
    wrapper._clamp_padded_position_ids = TransformersModel._clamp_padded_position_ids.__get__(wrapper)
    # 8913eb64 routed every forward through strategy.readout_forward; bind the REAL base method so
    # the use_cache=False assertion below still checks product behaviour, not a stub.
    wrapper.strategy = SimpleNamespace(readout_forward=TransformerStrategyBase.readout_forward.__get__(wrapper))
    TransformersModel._forward_with_task_readout(
        wrapper, model, 'causal_lm',
        {'position_ids': torch.tensor([[0, 1, -1]]), 'attention_mask': torch.tensor([[1, 1, 0]])})
    assert model.kwargs['position_ids'].min() == 0
    assert model.kwargs['use_cache'] is False


@pytest.mark.parametrize('marker', ['cu_seq_lens_q', 'cu_seqlens_q', 'packed_seq_params'])
def test_packed_batches_keep_their_tail_pad(marker):
    # In padding-free the -1 tail deliberately stays inside the last cu_seqlens segment;
    # turning it into 0 would invent a segment boundary.
    inputs = {'position_ids': torch.tensor([[0, 1, 2, -1]]), marker: torch.tensor([0, 3])}
    assert _clamp(inputs) is inputs


def test_packed_positions_detected_without_an_explicit_marker():
    inputs = {'position_ids': torch.tensor([[0, 1, 0, 1, -1]])}
    assert _clamp(inputs) is inputs


def test_mrope_axes_are_clamped_too():
    pos = torch.arange(4).reshape(1, 1, 4).expand(3, 2, 4).clone()
    pos[:, :, 3] = -1
    out = _clamp({'position_ids': pos})
    assert out['position_ids'].min() == 0
    assert torch.equal(out['position_ids'][:, :, :3], pos[:, :, :3])
# Copyright (c) ModelScope Contributors. All rights reserved.
import dataclasses
import json

import pytest
import torch
from torch import nn

from twinkle.checkpoint_engine.delta.protocol.wire import DeltaParam, checksum
from twinkle.checkpoint_engine.delta.rollout.sglang_loader import _assert_no_nan, apply_delta
from twinkle.sampler.sglang_sampler.weight_sync import DELTA_STREAM_END_MARKER, DELTA_STREAM_START_MARKER


class _CopyModel(nn.Module):
    """load_weights lands on param.copy_ -- the path _masked_copy covers."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]), requires_grad=False)
        self.untouched = nn.Parameter(torch.tensor([float('nan'), 7.0]), requires_grad=False)

    def load_weights(self, named):
        params = dict(self.named_parameters())
        for name, tensor in named:
            params[name].copy_(tensor)


class _UnmaskedModel(_CopyModel):
    """load_weights writes through add_ -- a path the NaN mask does NOT cover."""

    def load_weights(self, named):
        params = dict(self.named_parameters())
        for name, tensor in named:
            params[name].add_(tensor)


def _indices_flush(name, shape, positions, values, dtype=torch.float32):
    pos_u8 = torch.tensor(positions, dtype=torch.int32).view(torch.uint8)
    values = torch.tensor(values, dtype=dtype)
    param = DeltaParam(name=name, dtype=str(dtype).split('.')[-1], shape=list(shape),
                       pos_start=0, pos_end=pos_u8.numel(), pos_width=4,
                       val_start=0, val_end=values.numel())
    spec = {'encoding': 'indices', 'params': [dataclasses.asdict(param)],
            'checksum': int(checksum(pos_u8, values))}
    spec_u8 = torch.frombuffer(bytearray(json.dumps(spec).encode()), dtype=torch.uint8)
    return [('__delta_spec__', spec_u8), ('__positions__', pos_u8), ('__values__', values)]


def test_sparse_apply_writes_only_the_changed_positions():
    model = _CopyModel()
    apply_delta(model, _indices_flush('w', (4,), [1, 3], [20.0, 40.0]))
    torch.testing.assert_close(model.w.detach(), torch.tensor([1.0, 20.0, 3.0, 40.0]))


def test_a_preexisting_nan_in_an_unwritten_parameter_does_not_trip_the_scan():
    model = _CopyModel()  # 'untouched' holds NaN before the flush and is never written
    apply_delta(model, _indices_flush('w', (4,), [0], [9.0]))
    assert torch.isnan(model.untouched[0])
    assert model.w[0].item() == 9.0


def test_a_nan_that_leaks_through_an_unmasked_write_fails_loud():
    model = _UnmaskedModel()
    # The densified sparse tensor carries NaN sentinels at every unchanged position; an add_
    # write path is not covered by _masked_copy, so the sentinels leak into the weight.
    with pytest.raises(RuntimeError, match='delta apply left NaN'):
        apply_delta(model, _indices_flush('w', (4,), [1], [0.0]))


def test_assert_no_nan_reads_only_the_named_parameters():
    model = _CopyModel()
    _assert_no_nan(model, ['w'])  # 'untouched' is NaN but not named: no raise
    model.w.data[2] = float('nan')
    with pytest.raises(RuntimeError, match='delta apply left NaN'):
        _assert_no_nan(model, ['w'])


def test_dense_flush_replaces_the_whole_parameter():
    model = _CopyModel()
    values = torch.tensor([5.0, 6.0, 7.0, 8.0])
    empty_pos = torch.empty(0, dtype=torch.uint8)
    param = DeltaParam(name='w', dtype='float32', shape=[4], pos_start=0, pos_end=0,
                       pos_width=4, val_start=0, val_end=4)
    spec = {'encoding': 'dense', 'params': [dataclasses.asdict(param)],
            'checksum': int(checksum(empty_pos, values))}
    spec_u8 = torch.frombuffer(bytearray(json.dumps(spec).encode()), dtype=torch.uint8)
    apply_delta(model, [('__delta_spec__', spec_u8), ('__values__', values)])
    torch.testing.assert_close(model.w.detach(), values)


def test_delta_stream_end_marker_is_consumed_and_clears_assembler():
    model = _CopyModel()
    flush = _indices_flush('w', (4,), [1], [20.0])
    flush.append((DELTA_STREAM_END_MARKER, torch.zeros(1, dtype=torch.uint8)))
    apply_delta(model, flush)
    torch.testing.assert_close(model.w.detach(), torch.tensor([1.0, 20.0, 3.0, 4.0]))
    assert getattr(model, '_twinkle_delta_atomic_assembler', None) is None


def test_round_start_marker_discards_stale_pending_groups(monkeypatch):
    from twinkle.sampler.sglang_sampler import weight_sync

    class _PairModel(_CopyModel):

        def __init__(self):
            super().__init__()
            self.pair = nn.Module()
            self.pair.a = nn.Parameter(torch.zeros(4), requires_grad=False)
            self.pair.b = nn.Parameter(torch.zeros(4), requires_grad=False)

    monkeypatch.setattr(weight_sync, 'atomic_group_specs',
                        lambda config: (weight_sync.AtomicGroupSpec('pair', ('pair.a', 'pair.b')),))
    model = _PairModel()
    # Round 1 ends without the end marker, leaving a half-filled group on the model.
    apply_delta(model, _indices_flush('pair.a', (4, ), [0], [1.0]))
    pending = getattr(model, '_twinkle_delta_atomic_assembler', None)
    assert pending is not None and pending.pending

    # Round 2 starts with the same member name; the stale pending group must be dropped
    # before adding it, otherwise the assembler raises duplicate-member.
    round_start = _indices_flush('pair.a', (4, ), [0], [5.0])
    round_start.insert(0, (DELTA_STREAM_START_MARKER, torch.zeros(1, dtype=torch.uint8)))
    apply_delta(model, round_start)
    apply_delta(model, _indices_flush('pair.b', (4, ), [0], [6.0]))
    assert model.pair.a[0].item() == 5.0
    assert model.pair.b[0].item() == 6.0

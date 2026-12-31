# Copyright (c) ModelScope Contributors. All rights reserved.
import base64
import sys

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from twinkle.protocol.tensor_wire import TensorPayload, decode_tensor, encode_tensor, is_tensor_payload
from twinkle.protocol.types.data import WireInputFeature


@pytest.mark.parametrize('dtype,rank,valid', [
    (torch.uint8, 1, True), (torch.int32, 2, True), (torch.int64, 3, True),
    (torch.float32, 1, False), (torch.bool, 2, False), (torch.int32, 0, False), (torch.int64, 4, False),
])
def test_image_position_ids_match_list_constraints(dtype, rank, valid):
    ids = torch.ones((1,) * rank, dtype=dtype)
    for value in (ids.tolist(), encode_tensor(ids).model_dump()):
        if valid:
            feature = WireInputFeature(input_ids=[1], image_position_ids=value)
            assert feature.model_dump()['image_position_ids'] == value
        else:
            with pytest.raises(ValidationError, match='image_position_ids'):
                WireInputFeature(input_ids=[1], image_position_ids=value)


@pytest.mark.parametrize('source,dtype,raw', [
    (torch.tensor([[1., -2.], [0.5, 0.]], dtype=torch.bfloat16, requires_grad=True).T,
     'bfloat16', bytes.fromhex('803f 003f 00c0 0000')),
    (np.array([[1, -2]], dtype='>i4'), 'int32', bytes.fromhex('01000000 feffffff')),
    (torch.empty(2, 0, 3, dtype=torch.bool), 'bool', b''),
])
def test_tensor_wire_layout(source, dtype, raw):
    payload = encode_tensor(source)
    assert isinstance(payload, TensorPayload)
    wire = {
        'format': 'twinkle.tensor.v1',
        'dtype': dtype,
        'shape': list(source.shape),
        'data': base64.b64encode(raw).decode('ascii'),
    }
    assert payload.model_dump() == wire
    assert is_tensor_payload(payload) and is_tensor_payload(wire)
    for value in (wire, payload):
        result = decode_tensor(value)
        assert result.device.type == 'cpu' and not result.requires_grad
        assert result.dtype == getattr(torch, dtype)
        assert result.shape == source.shape
        assert result.tolist() == source.tolist()


def test_only_explicit_tensor_marker_matches():
    unmarked = {'dtype': 'uint8', 'shape': [1], 'data': 'AQ=='}
    assert not is_tensor_payload(unmarked)
    assert not is_tensor_payload(dict(unmarked, format='twinkle.tensor.v2'))
    assert encode_tensor(unmarked) is None
    assert encode_tensor([[1]]) is None


@pytest.mark.parametrize('override', [
    {'format': 'twinkle.tensor.v2'}, {'dtype': 'object'}, {'shape': [True]}, {'shape': [-1]},
    {'shape': [1] * 9}, {'shape': [0, 2**32], 'data': ''}, {'data': 'AQI='}, {'data': '!?=='},
])
def test_reject_invalid_tensor_payload(override):
    wire = {'format': 'twinkle.tensor.v1', 'dtype': 'uint8', 'shape': [1], 'data': 'AQ=='}
    with pytest.raises(ValueError):
        decode_tensor({**wire, **override})


def test_numpy_only_client(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    grid = np.array([[1, 3, 5]], dtype=np.int32)
    np.testing.assert_array_equal(decode_tensor(encode_tensor(grid)), grid, strict=True)
    pixels = decode_tensor({'format': 'twinkle.tensor.v1', 'dtype': 'bfloat16', 'shape': [2], 'data': 'gD8AwA=='})
    assert pixels.dtype.name == 'bfloat16'
    assert pixels.nbytes == 4
    np.testing.assert_array_equal(pixels.astype(np.float32), [1., -2.])
    assert encode_tensor(pixels).data == 'gD8AwA=='


def test_numpy_bfloat16_bits_and_capacity(monkeypatch):
    import ml_dtypes
    from twinkle.protocol import tensor_wire

    source = np.array([1., -2.], dtype=ml_dtypes.bfloat16)
    monkeypatch.setattr(tensor_wire, '_MAX_BYTES', source.nbytes)
    payload = encode_tensor(source)
    assert base64.b64decode(payload.data) == bytes.fromhex('803f 00c0')
    torch.testing.assert_close(decode_tensor(payload), torch.tensor([1., -2.], dtype=torch.bfloat16))
    monkeypatch.setitem(sys.modules, 'torch', None)
    assert encode_tensor(decode_tensor(payload)) == payload
    with pytest.raises(ValueError, match='exceeds'):
        encode_tensor(source.astype(np.float32))

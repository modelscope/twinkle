# Copyright (c) ModelScope Contributors. All rights reserved.
"""``length`` must mirror ``input_ids``' dimensionality on the wire: a multi-doc reranker row
carries one int per document; scalars stay accepted, absence stays optional, typing stays strict."""

import pytest
from pydantic import ValidationError

from twinkle.data_format.input_feature import InputFeature
from twinkle.protocol.types.data import WireInputFeature

_IDS = [[1] * 26, [1] * 27, [1] * 26]


def _row(**over):
    row = {'input_ids': _IDS, 'attention_mask': _IDS, 'labels': [1, 0, 0], 'length': [26, 27, 26]}
    row.update(over)
    return row


def test_multi_document_length_list_is_accepted():
    parsed = WireInputFeature.model_validate(_row())
    assert parsed.length == [26, 27, 26]
    assert len(parsed.input_ids) == 3


def test_scalar_length_still_accepted():
    parsed = WireInputFeature.model_validate({'input_ids': [1] * 26, 'length': 26})
    assert parsed.length == 26


def test_absent_length_stays_optional():
    assert WireInputFeature.model_validate({'input_ids': [1] * 26}).length is None


@pytest.mark.parametrize('bad', ['26', [26, 'x'], 26.0, [26.0]])
def test_length_stays_strict(bad):
    with pytest.raises(ValidationError):
        WireInputFeature.model_validate(_row(length=bad))


def test_local_input_feature_admits_the_same_shapes():
    annotation = InputFeature.__annotations__['length']
    assert int in getattr(annotation, '__args__', ())
    assert any(getattr(a, '__origin__', None) is list for a in getattr(annotation, '__args__', ()))
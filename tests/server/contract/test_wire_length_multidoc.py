# Copyright (c) ModelScope Contributors. All rights reserved.
"""``length`` must mirror ``input_ids``' dimensionality on the wire.

A reranker training row is MULTI-DOCUMENT: swift's ``_reranker_encode`` folds one encoded entry per
positive/negative into a ``defaultdict(list)``, so ``input_ids`` is ``[docs, tokens]`` and ``length``
is one int per document. ``Ints1to2`` already admits the 2-D ids, but ``length`` was ``StrictInt``,
so every remote reranker forward_backward died with
``inputs.list[...WireInputFeature].N.length: Input should be a valid integer, input_value=[26,27,26]``
while the identical row ran locally (``InputFeature`` is a TypedDict, not enforced at runtime).

PLAN (case | input | expected | kills):
 1 multi-doc | ids 3x26, length [26,27,26] | accepted, list preserved | the StrictInt-only bug itself
 2 scalar    | ids 1-D, length 26           | accepted                | widening breaking the 1-D path
 3 absent    | no length                   | accepted (None)         | making length required
 4 string    | length '26'                 | ValidationError         | loosening to Any / coercing str
 5 mixed     | length [26, 'x']            | ValidationError         | loosening the element type
 6 float     | length 26.0                 | ValidationError         | dropping StrictInt
 7 local     | InputFeature annotation     | admits int and list     | wire/local contract drift

Oracle = the observed reranker payload plus StrictInt's own refusals; hand-checked, not generated.
Reverse-verify: restore ``length: StrictInt | None`` -> case 1 RED (int_type on [26,27,26]),
cases 2/3 stay GREEN, 4/5/6 stay GREEN (they are refusals either way).
"""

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
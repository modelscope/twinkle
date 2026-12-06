# Copyright (c) ModelScope Contributors. All rights reserved.
"""The lazy export surface of twinkle.model must resolve key_belongs_to_adapter to the real predicate."""
from __future__ import annotations


def test_key_belongs_to_adapter_is_exported_from_twinkle_model():
    from twinkle.model import key_belongs_to_adapter
    from twinkle.model.state_dict_utils import key_belongs_to_adapter as origin

    assert callable(key_belongs_to_adapter)
    assert key_belongs_to_adapter is origin
    # the lazy export resolves to the real predicate, not a stub
    assert key_belongs_to_adapter('base_model.model.lin.lora_A.default.weight', 'default') is True
    assert key_belongs_to_adapter('base_model.model.lin.lora_A.other.weight', 'default') is False

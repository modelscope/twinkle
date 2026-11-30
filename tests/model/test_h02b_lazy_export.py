# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T7: the lazy export surface of twinkle.model resolves key_belongs_to_adapter.

The predicate itself is covered at tests/model/test_state_dict_utils.py::TestKeyBelongsToAdapter;
this pins the module-level lazy-export wiring added in the range (a typo there is an ImportError
at every consumer's `from twinkle.model import key_belongs_to_adapter`).
"""
from __future__ import annotations


def test_key_belongs_to_adapter_is_exported_from_twinkle_model():
    from twinkle.model import key_belongs_to_adapter
    from twinkle.model.state_dict_utils import key_belongs_to_adapter as origin

    assert callable(key_belongs_to_adapter)
    assert key_belongs_to_adapter is origin
    # the lazy export resolves to the real predicate, not a stub
    assert key_belongs_to_adapter('base_model.model.lin.lora_A.default.weight', 'default') is True
    assert key_belongs_to_adapter('base_model.model.lin.lora_A.other.weight', 'default') is False

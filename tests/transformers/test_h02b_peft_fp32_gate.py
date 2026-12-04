# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T18: load_peft_weights upcasts to the fp32 master ONLY under the FSDP2 wrap.

``set_peft_model_state_dict`` copies into the parameters' existing dtype. Only FSDP2 trains from
a float32 master (MixedPrecisionPolicy supplies the bf16 compute copy), so only there is the
bf16 rounding a loss of trained bits; plain accelerate keeps the model dtype and computes under
autocast, where an fp32 upcast mixes dtypes on non-autocast ops. The gate reads the REAL
``_get_fsdp_plugin`` off the accelerator state; the upcast itself
(``_match_master_weight_precision``) is the recorded seam -- its CALL is the behaviour under
test. The adapter load runs through real peft on a real (tiny) LoRA model, CPU.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from twinkle.model.transformers.strategy.accelerate import AccelerateStrategy


class _Tiny(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)


def _peft_model():
    model = get_peft_model(_Tiny(), LoraConfig(target_modules=['lin'], r=2))
    weights = {k: v.detach().clone() for k, v in model.state_dict().items() if 'lora_' in k}
    return model, weights


@pytest.mark.parametrize('fsdp_version,expected_calls', [(None, 0), (1, 0), (2, 1)])
def test_fp32_upcast_gate_follows_the_fsdp_plugin_version(fsdp_version, expected_calls):
    model, weights = _peft_model()
    strategy = object.__new__(AccelerateStrategy)
    plugin = None if fsdp_version is None else SimpleNamespace(fsdp_version=fsdp_version)
    strategy.accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    calls = []
    strategy._match_master_weight_precision = lambda m: calls.append(m)
    strategy._probe_load_precision = lambda *a, **k: None
    strategy.load_peft_weights(model, weights, adapter_name='default')
    assert len(calls) == expected_calls
    if expected_calls:
        assert calls[0] is model

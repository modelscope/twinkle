# Copyright (c) ModelScope Contributors. All rights reserved.
"""The lm_head GEMM skip is keyed on the active loss, not on a task name (device-free: CPU).

``_fused_lm_head_context`` decides per forward whether ``TransformersFusedCEPatch`` runs. PLAN:

| case                                                 | input                                   | expected                                   | failure it kills                                                       |
|------------------------------------------------------|-----------------------------------------|--------------------------------------------|------------------------------------------------------------------------|
| fused loss, labels, nobody else reads logits         | ``fused_lm_head=True``, labels, False   | patched inside, restored after             | forward never patches: Liger loss silently degrades to materialised CE  |
| fused loss but the caller asked for logits           | ``fused_lm_head=True``, labels, True    | not patched, no ``lm_head`` in outputs     | caller receives hidden states under the name ``logits``                |
| plain loss (the default ``Loss`` flag)               | no ``fused_lm_head``, labels, False     | not patched                                | a plain CE loss reads hidden states as logits: garbage loss / crash     |
| fused loss without labels                            | ``fused_lm_head=True``, labels None     | not patched                                | fused kernel called without targets                                     |

Reverse verification: drop the flag gate -> row 3 red; drop ``wants_logits`` -> row 2 red; drop the
labels gate -> row 4 red; return ``nullcontext`` unconditionally -> row 1 red.
"""
from types import SimpleNamespace

import torch
import torch.nn as nn

from twinkle.model.transformers.transformers import _fused_lm_head_context
from twinkle.patch.transformers_fused_ce import _identity_forward


class _Model(nn.Module):

    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(8, 31, bias=False)
        self.hidden = torch.randn(2, 5, 8)

    def forward(self):
        return {'logits': self.lm_head(self.hidden)}


def _assert_unpatched(model, outputs):
    assert 'lm_head' not in outputs
    assert torch.equal(outputs['logits'], model.lm_head(model.hidden))


def test_fused_loss_gets_hidden_states_and_the_lm_head_module():
    model = _Model()
    fused = SimpleNamespace(fused_lm_head=True, require_logits=True, require_logps=False)
    with _fused_lm_head_context(model, fused, labels=torch.zeros(2, 5), wants_logits=False):
        outputs = model()
        assert model.lm_head.forward.__func__ is _identity_forward
        assert torch.equal(outputs['logits'], model.hidden)  # vocab GEMM skipped
        assert outputs['lm_head'] is model.lm_head
    _assert_unpatched(model, model())


def test_fused_loss_runs_unpatched_when_the_caller_reads_logits():
    model = _Model()
    fused = SimpleNamespace(fused_lm_head=True, require_logits=True, require_logps=False)
    with _fused_lm_head_context(model, fused, labels=torch.zeros(2, 5), wants_logits=True):
        _assert_unpatched(model, model())


def test_loss_without_the_flag_never_sees_the_patch():
    model = _Model()
    plain = SimpleNamespace(require_logits=True, require_logps=False)
    with _fused_lm_head_context(model, plain, labels=torch.zeros(2, 5), wants_logits=False):
        _assert_unpatched(model, model())


def test_fused_loss_without_labels_runs_unpatched():
    model = _Model()
    fused = SimpleNamespace(fused_lm_head=True, require_logits=True, require_logps=False)
    with _fused_lm_head_context(model, fused, labels=None, wants_logits=False):
        _assert_unpatched(model, model())

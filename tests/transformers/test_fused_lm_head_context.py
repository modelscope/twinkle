# Copyright (c) ModelScope Contributors. All rights reserved.
"""The lm_head GEMM skip patches only when the active loss has ``fused_lm_head``,
labels are present, and the caller does not read logits."""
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


def test_fused_logps_gate_rejects_losses_requiring_values():
    from twinkle.model.transformers.transformers import _use_fused_logps

    model = _Model()
    labels = torch.zeros(2, 5)
    common = dict(
        enabled=True,
        model=model,
        task='causal_lm',
        labels=labels,
        return_logits=False,
        output_fields=frozenset(),
        enable_sampling_replay=False,
        loss_require_logps=True,
        loss_require_logits=False)
    plain = SimpleNamespace(require_logits=False, require_logps=True)
    assert _use_fused_logps(loss_instance=plain, **common)
    values_loss = SimpleNamespace(require_logits=False, require_logps=True, require_values=True)
    assert not _use_fused_logps(loss_instance=values_loss, **common)

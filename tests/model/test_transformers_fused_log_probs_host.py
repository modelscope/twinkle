# Copyright (c) ModelScope Contributors. All rights reserved.

"""Host-level fused_log_probs regression on a REAL single-rank Transformers forward_backward (C5).

The context unit tests (test_fused_lm_head_context) never run the fused ``fused_log_probs_from_head``
branch on a real model end to end. This builds a tiny self-contained Qwen2 checkpoint, runs the genuine
Transformers scheduler with ``fused_log_probs`` on and off, and asserts the per-token logps agree, the
gradient is real (lr>0, Delta theta>0), and the fused branch actually fired.
"""
import importlib.util

import pytest
import torch

from tests.model.test_megatron_fused_log_probs_host import _flat_logps, _rows, _tiny_model_dir

pytestmark = [
    pytest.mark.slow,
    pytest.mark.accel(1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA accelerator'),
]


@pytest.fixture(scope='module')
def tiny_dir():
    return _tiny_model_dir()


@pytest.fixture(scope='module')
def local_mesh():
    import twinkle
    from twinkle import DeviceMesh
    twinkle.initialize(mode='local', global_device_mesh=DeviceMesh.from_sizes())
    yield
    twinkle.shutdown()


@pytest.fixture
def fused_spy(monkeypatch):
    import twinkle.model.fused_log_probs as flp
    counts = {'fused': 0}
    fused = flp.fused_log_probs_from_head

    def spy(*a, **kw):
        counts['fused'] += 1
        return fused(*a, **kw)

    monkeypatch.setattr(flp, 'fused_log_probs_from_head', spy)
    return counts


def test_transformers_host_fused_logps_matches_dense(tiny_dir, local_mesh, fused_spy):
    from twinkle.loss import DPOLoss
    from twinkle.model import TransformersModel
    model = TransformersModel(model_id=tiny_dir, fused_log_probs=True, mixed_precision='bf16')
    model.set_loss(DPOLoss(reference_free=True))
    model.set_optimizer('AdamW', lr=1e-4)
    data = _rows()
    group = model.optimizer_group[model._get_default_group()]

    out_f = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert fused_spy['fused'] > 0, 'fused branch did not fire on the fused pass'
    lp_f = _flat_logps(out_f)
    model.zero_grad()

    model._fused_log_probs = False
    fused_before_dense = fused_spy['fused']
    out_d = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert fused_spy['fused'] == fused_before_dense, 'dense pass must not call the fused kernel'
    lp_d = _flat_logps(out_d)
    model.zero_grad()
    model._fused_log_probs = True

    assert lp_f.shape == lp_d.shape
    assert torch.isfinite(torch.tensor([out_f['loss'], out_d['loss']])).all()
    rel = ((lp_f - lp_d).abs() / lp_d.abs().clamp(min=1e-6)).max().item()
    assert rel <= 1e-3, f'fused vs dense logps max relative diff {rel} exceeds 1e-3'

    param = next(p for p in model.model.parameters() if p.requires_grad)
    before = param.detach().float().clone()
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_f = group._last_grad_norm
    delta = (param.detach().float() - before).abs().max().item()
    model._fused_log_probs = False
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_d = group._last_grad_norm
    model._fused_log_probs = True

    assert gn_f > 0 and gn_d > 0 and delta > 0, (gn_f, gn_d, delta)
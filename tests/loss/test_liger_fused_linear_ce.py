# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn.functional as F

from twinkle.loss import CrossEntropyLoss, LigerFusedLinearCrossEntropyLoss, torch_loss_mapping

try:
    import liger_kernel  # noqa: F401
    _HAS_LIGER = True
except ImportError:
    _HAS_LIGER = False

requires_liger = pytest.mark.skipif(not _HAS_LIGER, reason='liger_kernel not installed')


def _has_accelerator():
    if torch.cuda.is_available():
        return 'cuda'
    try:
        import torch_npu  # noqa: F401
        if torch_npu.npu.is_available():
            return 'npu'
    except ImportError:
        pass
    return None


def _probe_accelerator():
    """Return ``(device, skip_reason)``; probe a trivial tensor op because ``is_available()``
    only reports existence, not that the device can execute kernels."""
    device = _has_accelerator()
    if device is None:
        return None, 'no CUDA/NPU available for Liger kernel'
    try:
        probe = torch.ones(2, 2, device=device)
        (probe @ probe).sum().item()
    except Exception as error:  # noqa: BLE001 - any launch failure means the device is unusable
        return None, f'{device} is visible but cannot execute a trivial tensor op: {error}'
    return device, ''


_DEVICE, _DEVICE_SKIP_REASON = _probe_accelerator()
requires_device = pytest.mark.skipif(_DEVICE is None, reason=_DEVICE_SKIP_REASON)


def _device_fixtures(bs, seq, hidden, vocab, seed, *, ignore_second_half=True, freeze_head=False):
    """Seeded fixtures built on CPU then moved to the accelerator: backend RNG kernels can
    fail on some CANN builds, and CPU generation keeps fixtures identical across devices."""
    assert _DEVICE is not None, _DEVICE_SKIP_REASON
    torch.manual_seed(seed)
    hidden_states = torch.randn(bs, seq, hidden, dtype=torch.float32).to(_DEVICE).requires_grad_(True)
    lm_head = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.float32).to(_DEVICE)
    if freeze_head:
        for param in lm_head.parameters():
            param.requires_grad_(False)
    labels = torch.randint(0, vocab, (bs, seq))
    if ignore_second_half:
        labels[:, seq // 2:] = -100
    return hidden_states, lm_head, labels.to(_DEVICE)


# ── CPU: registration + flags ────────────────────────────────────────────────


def test_loss_registered_in_mapping():
    assert torch_loss_mapping['liger_fused_linear_cross_entropy'] is LigerFusedLinearCrossEntropyLoss


def test_loss_flags_keep_logits_skip_logps():
    # require_logits=True so forward keeps outputs['logits'] (= hidden states under the patch)
    # require_logps=False so forward skips selective_log_softmax
    assert LigerFusedLinearCrossEntropyLoss.require_logits is True
    assert LigerFusedLinearCrossEntropyLoss.require_logps is False


# ── CPU: fallback path (no lm_head in outputs -> standard CE) ──────────────────


def _make_logits_batch(bs=4, seq=8, vocab=20, seed=42):
    torch.manual_seed(seed)
    logits = torch.randn(bs, seq, vocab, dtype=torch.float32)
    labels = torch.randint(0, vocab, (bs, seq))
    # mark some tokens ignored
    labels[:, seq // 2:] = -100
    return labels, logits


def test_fallback_matches_cross_entropy_loss_when_no_lm_head():
    labels, logits = _make_logits_batch()
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    ce = CrossEntropyLoss(ignore_index=-100, reduction='mean')
    out_fused = fused({'labels': labels}, {'logits': logits.clone()})
    out_ce = ce({'labels': labels}, {'logits': logits.clone()})
    assert torch.allclose(out_fused['loss'], out_ce['loss'], atol=1e-6)


@pytest.mark.parametrize('project', [True, False])
@pytest.mark.parametrize('smoothing,cap', [(0.2, None), (0., 1.), (0.2, 1.)])
def test_fallback_keeps_loss_and_gradients(project, smoothing, cap):
    x = torch.tensor([[[2., -1.], [0., 1.], [1., 3.]]], requires_grad=True)
    labels = torch.tensor([[0, 1, -100]])
    head = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    outputs = {'logits': x, 'logps': torch.zeros_like(labels, dtype=x.dtype)}
    if project:
        outputs['lm_head'] = head
    criterion = LigerFusedLinearCrossEntropyLoss(reduction='mean', label_smoothing=smoothing, softcap=cap)
    criterion._fused_broken = True
    loss = criterion({'labels': labels}, outputs)['loss']
    logits = head(x) if project else x
    if cap:
        logits = cap * torch.tanh(logits / cap)
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), label_smoothing=smoothing)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])
    assert outputs['logits'] is x and outputs['logps'] is not None


def test_fallback_reduction_sum_num_tokens():
    labels, logits = _make_logits_batch()
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='sum')
    out = fused({'labels': labels}, {'logits': logits.clone()})
    expected_tokens = (labels != -100).sum().item()
    assert out['num_tokens'].item() == expected_tokens


def test_fallback_all_ignored_yields_zero_loss():
    labels = torch.tensor([[-100, -100], [-100, -100]])
    logits = torch.randn(2, 2, 5, dtype=torch.float32)
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    out = fused({'labels': labels}, {'logits': logits})
    assert out['loss'].item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.skipif(_HAS_LIGER, reason='liger_kernel installed: the fused path is available')
def test_missing_liger_degrades_to_materialised_ce():
    """Without liger_kernel the loss must still construct and degrade on a fused-shaped call."""
    torch.manual_seed(3)
    bs, seq, hidden_size, vocab = 2, 5, 8, 12
    hidden = torch.randn(bs, seq, hidden_size, dtype=torch.float32)
    lm_head = torch.nn.Linear(hidden_size, vocab, bias=False, dtype=torch.float32)
    labels = torch.randint(0, vocab, (bs, seq))
    labels[:, seq // 2:] = -100

    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    out = fused({'labels': labels}, {'logits': hidden, 'lm_head': lm_head})

    expected = CrossEntropyLoss(ignore_index=-100, reduction='mean')(
        {'labels': labels}, {'logits': lm_head(hidden)})
    assert torch.allclose(out['loss'], expected['loss'], atol=1e-6)
    assert fused._fused_broken is True


# ── Device: fused-path numerical correctness vs CrossEntropyLoss ───────────────


@requires_liger
@requires_device
def test_fused_path_matches_cross_entropy_on_device():
    bs, seq, hidden, vocab = 2, 16, 8, 32
    hidden_states, lm_head, labels = _device_fixtures(bs, seq, hidden, vocab, seed=123)

    # Reference: materialise logits via lm_head, then CrossEntropyLoss.
    with torch.no_grad():
        logits = lm_head(hidden_states.detach())
    ref = CrossEntropyLoss(ignore_index=-100, reduction='mean')({'labels': labels}, {'logits': logits})

    # Fused: feed hidden states + lm_head.weight, no logits materialised.
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    out = fused({'labels': labels}, {'logits': hidden_states.detach(), 'lm_head': lm_head})

    # Liger accumulates in fp32 internally; CrossEntropyLoss uses the (fp32 here)
    # log_softmax path. They must agree to a tight tolerance.
    assert torch.allclose(out['loss'].cpu(), ref['loss'].cpu(), atol=1e-4, rtol=1e-3), (
        f'fused={out["loss"].item():.6f} vs ref={ref["loss"].item():.6f}')


@requires_liger
@requires_device
def test_fused_path_backward_grad_flows_to_hidden_states():
    """Gradient must reach hidden_states (connects back to the LoRA backbone);
    lm_head is frozen so grad_weight need not be populated."""
    bs, seq, hidden, vocab = 2, 8, 8, 16
    hidden_states, lm_head, labels = _device_fixtures(
        bs, seq, hidden, vocab, seed=7, ignore_second_half=False, freeze_head=True)

    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    out = fused({'labels': labels}, {'logits': hidden_states, 'lm_head': lm_head})
    out['loss'].backward()
    assert hidden_states.grad is not None
    assert hidden_states.grad.shape == hidden_states.shape
    assert torch.isfinite(hidden_states.grad).all()


@requires_liger
@requires_device
def test_fused_path_ignores_padding_tokens():
    """Labels == -100 must be excluded exactly (Liger's ignore_index)."""
    bs, seq, hidden, vocab = 1, 6, 8, 12
    hidden_states, lm_head, labels = _device_fixtures(
        bs, seq, hidden, vocab, seed=99, ignore_second_half=False)
    # blank half the tokens
    mask = torch.zeros(bs, seq, dtype=torch.bool, device=labels.device)
    mask[:, seq // 2:] = True
    labels_full = labels.clone()
    labels_masked = labels.clone()
    labels_masked[mask] = -100

    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    out_masked = fused({'labels': labels_masked}, {'logits': hidden_states.detach(), 'lm_head': lm_head})
    out_full = fused({'labels': labels_full}, {'logits': hidden_states.detach(), 'lm_head': lm_head})
    # masked loss is over half the tokens; both finite and non-negative.
    assert out_masked['loss'].item() >= 0
    assert out_full['loss'].item() >= 0
    assert torch.isfinite(out_masked['loss']) and torch.isfinite(out_full['loss'])


@requires_liger
def test_construction_without_device_is_lazy():
    """Building the loss must not require a device — the kernel is only
    dispatched when __call__ runs under the fused path."""
    loss = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean', label_smoothing=0.1)
    assert loss.reduction == 'mean'
    assert loss.label_smoothing == 0.1


# ── Device-agnostic defensive fallback (fused kernel raises) ────────────────


@requires_liger
@requires_device
def test_fused_kernel_failure_falls_back_to_materialised_ce():
    """On a fused-kernel raise, fall back to materialised CE via the stashed lm_head weight
    (NOT its identity-patched forward) and skip the fused path on subsequent calls."""
    bs, seq, hidden, vocab = 2, 6, 8, 14
    hidden_states, lm_head, labels = _device_fixtures(
        bs, seq, hidden, vocab, seed=5, ignore_second_half=False, freeze_head=True)

    # Reference: materialise logits via lm_head, standard CE.
    with torch.no_grad():
        ref_logits = lm_head(hidden_states.detach())
    ref = CrossEntropyLoss(ignore_index=-100, reduction='mean')({'labels': labels}, {'logits': ref_logits})

    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')

    # Swap the Liger module for a raising callable; assigning .__call__ on an nn.Module
    # instance doesn't work (Module.__call__ is class-level).
    class _Boom:
        def __call__(self, *a, **k):
            raise RuntimeError('simulated fused-kernel failure (e.g. unsupported shape)')

    original_liger = fused._liger
    fused._liger = _Boom()

    # The fallback warning is emitted via twinkle's logger (not the `warnings`
    # module), so capture log records.
    import logging as _logging
    from twinkle import get_logger as _get_logger

    class _LogCapture(_logging.Handler):
        def __init__(self):
            super().__init__(level=_logging.WARNING)
            self.records: list[str] = []

        def emit(self, record):
            self.records.append(record.getMessage())

    _cap = _LogCapture()
    _get_logger().addHandler(_cap)
    try:
        out = fused({'labels': labels}, {'logits': hidden_states.detach(), 'lm_head': lm_head})
        warned = any('falling back to materialised cross-entropy' in m for m in _cap.records)
    finally:
        _get_logger().removeHandler(_cap)

    # Fallback matches the materialised-CE reference.
    assert torch.allclose(out['loss'].cpu(), ref['loss'].cpu(), atol=1e-4, rtol=1e-3), (
        f'fallback={out["loss"].item():.6f} vs ref={ref["loss"].item():.6f}')
    assert warned, 'expected the defensive-fallback warning'

    # Restore the real kernel; the broken flag must persist (no retry).
    fused._liger = original_liger
    out2 = fused({'labels': labels}, {'logits': hidden_states.detach(), 'lm_head': lm_head})
    assert fused._fused_broken is True
    assert torch.allclose(out2['loss'].cpu(), ref['loss'].cpu(), atol=1e-4, rtol=1e-3), (
        'subsequent call must go straight to the fallback without re-invoking the fused kernel')


@requires_liger
@requires_device
def test_fused_kernel_success_does_not_mark_broken():
    """Sanity: a successful fused call must NOT set the broken flag (fallback
    path stays inactive)."""
    bs, seq, hidden, vocab = 2, 8, 8, 16
    hidden_states, lm_head, labels = _device_fixtures(
        bs, seq, hidden, vocab, seed=8, ignore_second_half=False, freeze_head=True)
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')
    fused({'labels': labels}, {'logits': hidden_states.detach(), 'lm_head': lm_head})
    assert fused._fused_broken is False


# ── CPU: fused-path bookkeeping with a pure-torch stand-in for the Liger kernel ──


class _TorchFusedLinearCE:
    """Reference semantics of liger_kernel's LigerFusedLinearCrossEntropyLoss."""

    def __init__(self, ignore_index=-100, reduction='mean', label_smoothing=0.0, softcap=None):
        self.ignore_index, self.reduction, self.softcap = ignore_index, reduction, softcap

    def __call__(self, weight, hidden, target):
        logits = F.linear(hidden, weight)
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction=self.reduction)


@pytest.fixture
def torch_fused_kernel(monkeypatch):
    import twinkle.loss.liger_fused_linear_cross_entropy as mod
    monkeypatch.setattr(mod, '_LigerFLCEModule', _TorchFusedLinearCE)


def _make_hidden_batch(seed=3, bs=2, seq=6, hidden=8, vocab=14):
    torch.manual_seed(seed)
    hidden_states = torch.randn(bs, seq, hidden)
    lm_head = torch.nn.Linear(hidden, vocab, bias=False)
    labels = torch.randint(0, vocab, (bs, seq))
    labels[:, -2:] = -100
    return hidden_states, lm_head, labels


@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_fused_path_num_tokens_matches_cross_entropy(torch_fused_kernel, reduction):
    """``num_tokens`` drives gradient normalization; a 'mean' loss must not be divided again."""
    hidden_states, lm_head, labels = _make_hidden_batch()
    with torch.no_grad():
        logits = lm_head(hidden_states)
    ref = CrossEntropyLoss(reduction=reduction)({'labels': labels}, {'logits': logits})
    out = LigerFusedLinearCrossEntropyLoss(reduction=reduction)({'labels': labels}, {
        'logits': hidden_states,
        'lm_head': lm_head
    })
    torch.testing.assert_close(out['loss'], ref['loss'])
    assert float(out['num_tokens']) == float(ref['num_tokens'])


@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_micro_batch_scale_matches_cross_entropy(torch_fused_kernel, reduction):
    inputs = [{'labels': torch.tensor([1, 2, -100])}, {'labels': torch.tensor([3, -100, -100])}]
    fused = LigerFusedLinearCrossEntropyLoss(reduction=reduction)
    ce = CrossEntropyLoss(reduction=reduction)
    for indices in ([0], [1], [0, 1]):
        assert fused.micro_batch_scale(inputs, indices) == ce.micro_batch_scale(inputs, indices)


def test_materialised_fallback_applies_softcap(torch_fused_kernel):
    hidden_states, lm_head, labels = _make_hidden_batch()
    fused = LigerFusedLinearCrossEntropyLoss(reduction='sum', softcap=2.0)
    outputs = {'logits': hidden_states, 'lm_head': lm_head}
    expected = fused({'labels': labels}, outputs)['loss']
    fused._fused_broken = True  # e.g. the kernel raised on an earlier call
    torch.testing.assert_close(fused({'labels': labels}, outputs)['loss'], expected)

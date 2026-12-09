# Copyright (c) ModelScope Contributors. All rights reserved.
"""Gradient-partition digest, averaged_gradients lane: entries carry content bits plus buffer
identity, fingerprints are order-independent, and unreadable gradients are named, not empty.
"""
from types import SimpleNamespace

import torch

from twinkle.model.transformers.strategy import deepspeed as ds
from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
from twinkle.utils.torch_utils import bits_fingerprint


def make_strategy(monkeypatch, averaged):
    """A DeepSpeedStrategy built via ``__new__`` (the digest never reads ``__init__`` state),
    with ``_resolve_engine`` pointed at a fake optimizer holding real CPU tensors."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    engine = SimpleNamespace(optimizer=SimpleNamespace(averaged_gradients=averaged))
    monkeypatch.setattr(ds, '_resolve_engine', lambda model: engine)
    return DeepSpeedStrategy.__new__(DeepSpeedStrategy)


def test_averaged_entry_carries_identity_fields(monkeypatch):
    grad = torch.arange(12, dtype=torch.float32)
    strategy = make_strategy(monkeypatch, {0: [grad]})
    out = strategy.engine_grad_partition_digest(object())
    entry = out['averaged_gradients[0][0]']
    assert isinstance(entry, dict), 'a bare aggregate has no identity criterion'
    assert len(entry['agg']) == 3
    assert len(entry['bits']) == 2
    assert entry['numel'] == 12
    assert entry['bits'] == bits_fingerprint(grad.flatten())
    for key in ('ptr', 'storage_ptr', 'device', 'dtype'):
        assert key in entry, f'buffer identity missing {key}'
    assert entry['dtype'] == 'torch.float32'


def test_content_change_is_detected_by_bits(monkeypatch):
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = torch.tensor([1.0, 2.0, 3.5, 4.0])  # one non-max element moved
    strategy = make_strategy(monkeypatch, {0: [a, b]})
    out = strategy.engine_grad_partition_digest(object())
    assert out['averaged_gradients[0][0]']['bits'] != out['averaged_gradients[0][1]']['bits']


def test_fingerprint_is_order_independent(monkeypatch):
    grad = torch.tensor([1.0, 2.0, 3.0, 4.0])
    permuted = grad[torch.tensor([3, 1, 0, 2])]
    strategy = make_strategy(monkeypatch, {0: [grad, permuted]})
    out = strategy.engine_grad_partition_digest(object())
    assert out['averaged_gradients[0][0]']['bits'] == out['averaged_gradients[0][1]']['bits']


def test_order_sensitive_fingerprint_catches_permutations():
    grad = torch.tensor([1.0, 2.0, 3.0, 4.0])
    permuted = grad[torch.tensor([3, 1, 0, 2])]
    assert bits_fingerprint(grad, order_sensitive=True) != bits_fingerprint(permuted, order_sensitive=True)
    # The default stays order-independent: partition digests compare reordered views.
    assert bits_fingerprint(grad) == bits_fingerprint(permuted)
    changed = torch.tensor([1.0, 2.0, 3.5, 4.0])
    assert bits_fingerprint(grad, order_sensitive=True) != bits_fingerprint(changed, order_sensitive=True)


def test_sources_registers_every_averaged_name(monkeypatch):
    grad = torch.ones(4)
    strategy = make_strategy(monkeypatch, {0: [grad], 1: [grad.clone()]})
    out = strategy.engine_grad_partition_digest(object())
    assert 'averaged_gradients[0][0]' in out['sources']
    assert 'averaged_gradients[1][0]' in out['sources']


def test_aliased_views_share_storage_but_not_ptr(monkeypatch):
    base = torch.arange(8, dtype=torch.float32)
    view_a = base[0:4]
    view_b = base[4:8]
    strategy = make_strategy(monkeypatch, {0: [view_a, view_b]})
    out = strategy.engine_grad_partition_digest(object())
    ea = out['averaged_gradients[0][0]']
    eb = out['averaged_gradients[0][1]']
    assert ea['storage_ptr'] == eb['storage_ptr']
    assert ea['ptr'] != eb['ptr']


def test_unreadable_gradient_is_named_not_empty(monkeypatch):
    strategy = make_strategy(monkeypatch, {})
    out = strategy.engine_grad_partition_digest(object())
    assert out['sources'] == []
    assert 'unreadable' in out
    assert 'averaged_gradients' in out['unreadable']

# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T48/T49/T51/T52: the all-devices RNG snapshot/restore platform family.

``torch.manual_seed`` reseeds every visible device; the new ``get/set_device_rng_state_all``
statics must dispatch to the resolved platform, return None / no-op without an accelerator,
and keep the list shape on the single-device (MPS) and old-torch_npu degradation paths.
All hardware boundaries are faked (no card touched): torch.cuda.is_available and the rng
entries are recorders, torch.mps / torch.npu are fake namespaces.
"""
from __future__ import annotations

import sys
import types

import torch

from twinkle.utils.platforms.base import Platform
from twinkle.utils.platforms.gpu import GPU
from twinkle.utils.platforms.mps import MPS
from twinkle.utils.platforms.npu import NPU


def _fake_cuda(monkeypatch, available):
    states = [torch.ByteTensor([1, 2, 3]), torch.ByteTensor([4, 5, 6])]
    record = {'get_all': 0, 'set_all': []}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all',
                        lambda: record.__setitem__('get_all', record['get_all'] + 1) or states)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda s: record['set_all'].append(s))
    return states, record


def test_platform_statics_dispatch_to_the_resolved_platform(monkeypatch):
    """T48: the Platform statics route to the resolved platform's all-devices methods."""
    states, record = _fake_cuda(monkeypatch, available=True)
    assert Platform.get_device_rng_state_all() is states
    Platform.set_device_rng_state_all(states)
    assert record['set_all'] == [states]


def test_platform_statics_without_an_accelerator(monkeypatch):
    """T48: no accelerator -> None, and set(None) is a no-op (never dispatches)."""
    states, record = _fake_cuda(monkeypatch, available=False)
    assert Platform.get_device_rng_state_all() is None
    Platform.set_device_rng_state_all(None)
    assert record['get_all'] == 0 and record['set_all'] == []


def test_gpu_all_devices_guards_and_delegates(monkeypatch):
    """T49: GPU delegates to torch.cuda's all-devices API only when available."""
    states, record = _fake_cuda(monkeypatch, available=False)
    assert GPU.get_device_rng_state_all() is None
    GPU.set_device_rng_state_all(states)
    assert record['set_all'] == []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert GPU.get_device_rng_state_all() is states
    GPU.set_device_rng_state_all(states)
    assert record['set_all'] == [states]


def test_mps_single_device_list_shape(monkeypatch):
    """T51: MPS wraps the current-device state in a list; set restores states[0]."""
    state = torch.ByteTensor([7, 8])
    restored = []
    fake = types.SimpleNamespace(get_rng_state=lambda: state,
                                 set_rng_state=lambda s: restored.append(s))
    monkeypatch.setattr(torch, 'mps', fake, raising=False)
    assert MPS.get_device_rng_state_all() == [state]
    MPS.set_device_rng_state_all([state])
    assert restored == [state]
    # no mps rng API -> None, not [None]
    monkeypatch.setattr(torch, 'mps', types.SimpleNamespace(), raising=False)
    assert MPS.get_device_rng_state_all() is None


def _fake_npu(monkeypatch, with_all_api):
    state = torch.ByteTensor([9])
    record = {'set': [], 'set_all': []}
    ns = types.SimpleNamespace(is_available=lambda: True,
                               get_rng_state=lambda: state,
                               set_rng_state=lambda s: record['set'].append(s))
    if with_all_api:
        ns.get_rng_state_all = lambda: [state, state]
        ns.set_rng_state_all = lambda s: record['set_all'].append(s)
    monkeypatch.setattr(torch, 'npu', ns, raising=False)
    monkeypatch.setitem(sys.modules, 'torch_npu', types.ModuleType('torch_npu'))
    return state, record


def test_npu_old_torch_npu_degrades_to_the_current_device(monkeypatch):
    """T52: without the all-API the get side degrades to [current-device state] and the set
    side restores states[0] -- the list shape stays symmetric."""
    state, record = _fake_npu(monkeypatch, with_all_api=False)
    assert NPU.get_device_rng_state_all() == [state]
    NPU.set_device_rng_state_all([state])
    assert record['set'] == [state] and record['set_all'] == []


def test_npu_with_the_all_api_delegates(monkeypatch):
    state, record = _fake_npu(monkeypatch, with_all_api=True)
    assert NPU.get_device_rng_state_all() == [state, state]
    NPU.set_device_rng_state_all([state, state])
    assert record['set_all'] == [[state, state]] and record['set'] == []


def test_npu_without_torch_npu_returns_none(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch_npu', None)
    assert NPU.get_device_rng_state_all() is None
    NPU.set_device_rng_state_all([torch.ByteTensor([1])])  # no-op, no raise

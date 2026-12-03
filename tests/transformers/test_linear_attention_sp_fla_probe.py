# Copyright (c) ModelScope Contributors. All rights reserved.
"""Probe-binding tests for ``linear_attention_sp``'s fla availability detection.

The module must follow the import-as-probe semantics the kernel/ops/fla chain
establishes (see ``test_fla_does_not_flip_flag_when_fla_missing``): a missing or
broken fla package degrades to the torch fallback (``_FLA_* = None``) instead of
crashing the import, and ``TWINKLE_NPU_FLA=0`` must clear the module-level
bindings on NPU hosts so the kill-switch also covers them.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

# Importing the real module runs the production probe once for free: on a host
# without fla this must simply yield None bindings, never raise.
from twinkle.model.transformers.strategy.sequence_parallel import linear_attention_sp

_MODULE_PATH = Path(linear_attention_sp.__file__).resolve()


def _exec_module_scratch():
    """Execute linear_attention_sp.py in a scratch namespace and return the module.

    A scratch namespace (instead of reloading the real module) keeps the module-level
    probe's side effects away from the rest of the test session.
    """
    spec = importlib.util.spec_from_file_location('_linear_attention_sp_probe', _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub_fla_unavailable(monkeypatch):
    """Stub every fla module the probe imports as unimportable.

    Stubbing only the top-level package is not enough: once a submodule is present
    in sys.modules, ``from fla.x.y import z`` resolves straight from the cache
    without ever touching the parent (same reasoning as
    ``test_fla_does_not_flip_flag_when_fla_missing``).
    """
    for name in ('fla', 'fla.modules', 'fla.modules.convolution', 'fla.ops', 'fla.ops.gated_delta_rule'):
        monkeypatch.setitem(sys.modules, name, None)


def test_broken_fla_degrades_to_torch_fallback(monkeypatch):
    """fla installed but its operators cannot be imported: the module still imports
    and binds the torch fallback instead of crashing at import time."""
    _stub_fla_unavailable(monkeypatch)
    module = _exec_module_scratch()
    assert module._FLA_CAUSAL_CONV1D_FN is None
    assert module._FLA_CHUNK_GATED_DELTA_RULE is None


def test_importable_fla_binds_operators():
    pytest.importorskip('fla')
    from fla.modules.convolution import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    module = _exec_module_scratch()
    assert module._FLA_CAUSAL_CONV1D_FN is causal_conv1d
    assert module._FLA_CHUNK_GATED_DELTA_RULE is chunk_gated_delta_rule


def test_npu_kill_switch_clears_bindings(monkeypatch):
    """TWINKLE_NPU_FLA=0 must clear the module-level bindings on NPU hosts:
    otherwise the raw fla kernels silently bypass the kill-switch and the
    npu_causal_conv1d_fn layout adapter."""
    pytest.importorskip('fla')
    monkeypatch.setenv('TWINKLE_NPU_FLA', '0')
    # Fake torch_npu as present: find_spec must succeed without importing it.
    spec = importlib.util.spec_from_loader('torch_npu', loader=None)
    monkeypatch.setitem(sys.modules, 'torch_npu', importlib.util.module_from_spec(spec))
    module = _exec_module_scratch()
    assert module._FLA_CAUSAL_CONV1D_FN is None
    assert module._FLA_CHUNK_GATED_DELTA_RULE is None


def test_npu_default_env_keeps_bindings(monkeypatch):
    """TWINKLE_NPU_FLA enabled (explicitly or by default) keeps the bindings: the
    npu layout adapter layers on top at model-init time via instance patching."""
    pytest.importorskip('fla')
    monkeypatch.setenv('TWINKLE_NPU_FLA', '1')
    spec = importlib.util.spec_from_loader('torch_npu', loader=None)
    monkeypatch.setitem(sys.modules, 'torch_npu', importlib.util.module_from_spec(spec))
    module = _exec_module_scratch()
    from fla.modules.convolution import causal_conv1d

    assert module._FLA_CAUSAL_CONV1D_FN is causal_conv1d

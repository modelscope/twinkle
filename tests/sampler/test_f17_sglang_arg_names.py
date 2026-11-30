# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row 15-D-2 / R-2 / 15-F-4: sglang_engine_arg_names is public and fails loud.

Kills: 15-D-2 -- the probe was private and swallowed EVERY exception, silently disabling the
downstream default filters. Reverse: widen the except back to Exception and the non-ImportError
propagation assertion goes red.
Oracle: the installed sglang's ServerArgs field names (or None when sglang is absent).
"""
import sys
import types

import pytest

from twinkle.sampler.sglang_sampler import sglang_engine_arg_names

try:
    import sglang  # noqa: F401
    HAS_SGLANG = True
except ImportError:
    HAS_SGLANG = False


def test_probe_matches_the_installed_engine_or_reports_none():
    names = sglang_engine_arg_names()
    if HAS_SGLANG:
        assert isinstance(names, set) and names
        assert 'tp_size' in names
        assert 'mem_fraction_static' in names
    else:
        assert names is None


def test_a_non_importerror_probe_failure_propagates(monkeypatch):
    broken = types.ModuleType('sglang.srt.server_args')

    def _getattr(name):
        raise RuntimeError('probe exploded')

    broken.__getattr__ = _getattr
    for name in ('sglang', 'sglang.srt', 'sglang.srt.server_args'):
        monkeypatch.setitem(sys.modules, name, broken if name.endswith('server_args')
                            else types.ModuleType(name))
    with pytest.raises(RuntimeError, match='probe exploded'):
        sglang_engine_arg_names()


def test_importerror_still_reports_none(monkeypatch):
    for name in ('sglang', 'sglang.srt', 'sglang.srt.server_args'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import builtins
    real_import = builtins.__import__

    def _no_sglang(name, *args, **kwargs):
        if name.startswith('sglang'):
            raise ImportError('no sglang here')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', _no_sglang)
    assert sglang_engine_arg_names() is None

# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import pytest
import sys

from twinkle.utils import megatron_adaptor as runtime
from twinkle.utils.platforms import GPU, NPU
from twinkle.utils.platforms import _megatron_hook as hook


@pytest.fixture
def packages(tmp_path, monkeypatch):
    """Exercise the real import machinery without loading any installed Megatron packages."""
    monkeypatch.setattr(sys, 'meta_path', [f for f in sys.meta_path if f is not hook._MegatronFinder])
    monkeypatch.setattr(runtime, '_active', False)
    monkeypatch.setattr(runtime, '_failed', False)
    monkeypatch.setattr(runtime.Platform, 'device_prefix', staticmethod(lambda: 'npu'))
    for name in ('megatron', 'megatron.core', 'mcore_bridge', 'megatron_adaptor'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, 'mindspeed', None)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / 'megatron').mkdir()
    (tmp_path / 'megatron/__init__.py').touch()
    core = tmp_path / 'megatron/core.py'
    core.write_text('import megatron_adaptor as ma\nma.events.append("core")\nToken = object()')
    (tmp_path / 'mcore_bridge.py').write_text('from megatron.core import Token\n')
    (tmp_path / 'megatron_adaptor.py').write_text('events = ["ma"]\nfrom megatron.core import Token\n')
    monkeypatch.setattr(runtime, '_load_ma', lambda: importlib.import_module('megatron_adaptor'))
    yield
    for name in ('megatron', 'megatron.core', 'mcore_bridge', 'megatron_adaptor'):
        sys.modules.pop(name, None)


@pytest.mark.parametrize('first', ['megatron.core', 'mcore_bridge'])
def test_bootstrap_on_import_only(packages, first):
    GPU.bootstrap()
    assert hook._MegatronFinder not in sys.meta_path
    NPU.bootstrap()
    NPU.bootstrap()
    assert sys.meta_path.count(hook._MegatronFinder) == 1
    assert importlib.util.find_spec(first) is not None
    assert 'megatron_adaptor' not in sys.modules
    module = importlib.import_module(first)
    assert hook._MegatronFinder not in sys.meta_path
    assert sys.modules['megatron_adaptor'].events == ['ma', 'core']
    assert module.Token is sys.modules['megatron_adaptor'].Token
    assert module.__spec__.loader is module.__loader__
    assert module is importlib.import_module(first)


def test_failed_bootstrap_keeps_guard(packages, monkeypatch):
    NPU.bootstrap()

    def fail():
        raise ValueError('partial patch')

    monkeypatch.setattr(runtime, '_load_ma', fail)
    with pytest.raises(ValueError, match='partial patch'):
        importlib.import_module('megatron.core')
    with pytest.raises(RuntimeError, match='Restart'):
        importlib.import_module('mcore_bridge')

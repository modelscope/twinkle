# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for the server unpickle guards (starlette State / pydantic MockValSer).

On the unguarded stack, reconstructing a half-initialized instance re-enters
``__getattr__`` forever: the C unpickler probes ``__setstate__`` through
``__getattr__`` while the instance's state slots are still unfilled (``_state``
/ ``_attempt_rebuild`` read themselves back into ``__getattr__``; pydantic fixed
its own variant in 2.14.2). The guards *wrap* the upstream implementations:
only half-initialized instances take the protected path, everything else is
delegated verbatim -- pinned here via the ``PydanticUserError`` rebuild-failure
contract.
"""
import copy
import subprocess
import sys
from types import SimpleNamespace

import pytest

cloudpickle = pytest.importorskip('cloudpickle', reason='cloudpickle exercises the unpickle guard paths')
from starlette.datastructures import State  # noqa: E402

from twinkle_server import _compat_pickle  # noqa: E402,F401  (import applies the guards)


def _uninitialized(cls):
    """A fresh instance whose slots are never filled, as seen mid-unpickle."""
    return cls.__new__(cls)


def test_guards_are_applied_and_reapplication_is_a_noop():
    from pydantic._internal._mock_val_ser import MockValSer

    assert State.__getattr__._twinkle_safe
    assert MockValSer.__getattr__._twinkle_safe
    # Re-applying must not wrap the guards around themselves.
    _compat_pickle._apply_state_guard()
    _compat_pickle._apply_mock_val_ser_guard()
    state = State({'x': 1})
    assert state.x == 1


def test_state_normal_access_unchanged():
    state = State({'x': 1})
    assert state.x == 1
    state.y = 2  # State.__setattr__ writes through to _state
    assert state.y == 2
    # The missing-attribute message stays the upstream one, guard or no guard.
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        _ = state.missing


def test_uninitialized_state_does_not_recurse():
    state = _uninitialized(State)
    with pytest.raises(AttributeError, match="has no attribute 'anything'"):
        _ = state.anything


def test_state_cloudpickle_roundtrip():
    state = cloudpickle.loads(cloudpickle.dumps(State({'x': 1})))
    assert state.x == 1
    with pytest.raises(AttributeError):
        _ = state.missing


def test_mock_val_ser_initialized_contract_unchanged():
    """Fully initialized instances keep upstream's exact contract: delegation to the
    rebuilt object, and ``PydanticUserError`` (with code) when the rebuild yields
    nothing -- not the bare AttributeError the guard itself raises."""
    from pydantic import PydanticUserError
    from pydantic._internal._mock_val_ser import MockValSer

    class _Real:

        def validate_python(self, value):
            return value

    # Normal rebuild path: the attempt callback yields the real val/ser.
    mock = MockValSer('mock unavailable', code='mock-val-ser', val_or_ser='validator')
    mock._attempt_rebuild = lambda: _Real()
    assert mock.validate_python(1) == 1

    # Attempt yielding nothing turns into upstream's user-facing error carrying
    # the declared code ('validate_python' exists on the real SchemaValidator
    # surface, which is exactly when upstream raises PydanticUserError).
    mock = MockValSer('mock unavailable', code='mock-val-ser', val_or_ser='validator')
    mock._attempt_rebuild = lambda: None
    with pytest.raises(PydanticUserError, match='mock unavailable') as exc_info:
        _ = mock.validate_python
    assert exc_info.value.code == 'mock-val-ser'

    # Attributes unknown to the real validator surface keep upstream's plain
    # AttributeError (raised while the implementation checks that surface).
    mock = MockValSer('mock unavailable', code='mock-val-ser', val_or_ser='validator')
    mock._attempt_rebuild = lambda: None
    with pytest.raises(AttributeError, match='has no attribute'):
        _ = mock.no_such_attribute


def test_mock_val_ser_uninitialized_does_not_recurse():
    from pydantic._internal._mock_val_ser import MockValSer

    with pytest.raises(AttributeError):
        _ = getattr(_uninitialized(MockValSer), 'validate_python')


def test_mock_val_ser_copy_of_uninitialized_does_not_recurse():
    """copy/deepcopy reconstruct instances the same way the unpickler does; on
    pydantic < 2.14.2 this exact call recursed before the guard."""
    from pydantic._internal._mock_val_ser import MockValSer

    copied = copy.copy(_uninitialized(MockValSer))
    assert isinstance(copied, MockValSer)


def test_gateway_app_cloudpickle_roundtrip(monkeypatch):
    """A fully built gateway app survives a cloudpickle round-trip -- the same
    shipping Ray Serve performs towards its controller and replica processes."""
    from ray import serve

    from twinkle_server import deployment as app_scaffold
    from twinkle_server.gateway import app as gateway_mod

    gateway = SimpleNamespace(api_key='t', route_prefix='')
    monkeypatch.setattr(serve, 'get_replica_context', lambda: SimpleNamespace(
        servable_object=gateway, replica_id=SimpleNamespace(unique_id='replica-test')))

    captured = {}

    def fake_ingress(app):
        captured['app'] = app

        def _decorate(cls):
            return cls

        return _decorate

    def fake_deployment(*d_args, **d_kwargs):

        def _decorate(cls):

            class _Bound:

                def options(self, **_opts):
                    return self

                def bind(self, *_a, **_k):
                    return self

            return _Bound()

        return _decorate

    monkeypatch.setattr(app_scaffold.serve, 'ingress', fake_ingress)
    monkeypatch.setattr(app_scaffold.serve, 'deployment', fake_deployment)
    gateway_mod.build_gateway_app(deploy_options={})
    app = captured['app']
    assert app is not None

    restored = cloudpickle.loads(cloudpickle.dumps(app))
    paths = {getattr(route, 'path', None) for route in restored.routes}
    assert '/healthz' in paths


def test_import_twinkle_server_stays_light():
    """The guards sit on every ``twinkle_server`` import path, so they must not drag
    the runtime in (same contract tests/server/test_dependencies.py enforces)."""
    code = 'import twinkle_server\nimport sys\n' + (
        'assert not any(name in sys.modules for name in ('
        "'torch', 'ray', 'twinkle_server.launcher', 'twinkle_server.model.pool.actor', 'twinkle.hub.hub'"
        ')), sorted(sys.modules)\n')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

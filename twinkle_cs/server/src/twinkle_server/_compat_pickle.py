# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unpickle-time recursion guards for the twinkle server stack (starlette + pydantic).

Deserialization reconstructs instances with their state slots unfilled and probes
them for ``__setstate__`` while they are still half-built (the C unpickler's
``_PyObject_LookupAttr`` probe -- an invisible frame in tracebacks). On classes
whose ``__getattr__`` reads that very state, the probe re-enters ``__getattr__``
before the slot is filled and recurses forever:

- ``starlette.datastructures.State``: ``__getattr__`` reads the ``_state`` slot,
  which is only filled once unpickling applies the instance ``__dict__``;
- ``pydantic._internal._mock_val_ser.MockValSer``: same pattern via its
  ``_attempt_rebuild`` slot on pydantic <= 2.14.1 (>= 2.14.2 detects unset slots
  itself and raises ``AttributeError``).

The guards *wrap* the upstream implementations instead of replacing them: an
instance is half-initialized iff any of its state slots is still unfilled
(probed via ``object.__getattribute__``, which cannot re-enter ``__getattr__``),
and only such instances take the protected path. Everything else is delegated to
the original implementation verbatim, so upstream contracts -- the
``PydanticUserError``/code pair on a failed ``MockValSer`` rebuild, starlette's
exact error message and exception chaining -- cannot drift with dependency
upgrades.

The guards are imported eagerly from the package root, before ``_LazyModule``
replaces it: the Ray Serve controller and replica processes rehydrate the
cloudpickled gateway app in their own interpreter, and the app's object graph is
rooted in ``twinkle_server`` classes, so those imports install the guards before
the nested ``State``/``MockValSer`` instances are reconstructed. Logging stays on
the stdlib (mapped onto the ``twinkle.server`` hierarchy like ``deployment.py``
does): ``twinkle.utils.logger`` would configure the global ``twinkle`` logger and
drag the platform probe chain into the lightest server components as a side
effect of every ``twinkle_server`` import.
"""
import logging

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


def _apply_state_guard() -> None:
    """Keep ``State.__getattr__`` from re-entering itself on an unfilled ``_state``."""
    from starlette.datastructures import State

    original = getattr(State, '__getattr__', None)
    if original is None:
        logger.warning('[server-compat] _apply_state_guard skipped: '
                       'starlette.datastructures.State has no __getattr__ to guard')
        return
    if getattr(original, '_twinkle_safe', False):
        return

    def _safe_state_getattr(self, key):
        try:
            object.__getattribute__(self, '_state')
        except AttributeError:
            # Mid-unpickle/copy: mirror starlette's own message. The unpickler's
            # ``__setstate__`` probe suppresses this error and keeps building the
            # instance through a direct ``__dict__`` update, so the round-trip
            # still succeeds.
            message = "'{}' object has no attribute '{}'"
            raise AttributeError(message.format(self.__class__.__name__, key)) from None
        return original(self, key)

    _safe_state_getattr._twinkle_safe = True
    State.__getattr__ = _safe_state_getattr
    logger.debug('Applied the starlette State unpickle guard.')


def _apply_mock_val_ser_guard() -> None:
    """Keep ``MockValSer.__getattr__`` safe on unfilled slots mid-deserialization."""
    import pydantic._internal._mock_val_ser as _mvs

    mock_cls = _mvs.MockValSer
    original = getattr(mock_cls, '__getattr__', None)
    if original is None:
        logger.warning('[server-compat] _apply_mock_val_ser_guard skipped: '
                       'pydantic MockValSer has no __getattr__ to guard (upstream no longer recurses?)')
        return
    if getattr(original, '_twinkle_safe', False):
        return

    slots = tuple(getattr(mock_cls, '__slots__', ()))

    def _safe_mock_getattr(self, item):
        # A slot name only reaches ``__getattr__`` when it was never assigned, i.e.
        # the instance was created without ``__init__`` (mid-copy/unpickle). Older
        # pydantic then reads the unfilled slot again and recurses; hand back the
        # plain ``AttributeError`` for the requested attribute instead. Fully
        # initialized instances keep the original implementation's contract, down
        # to the ``PydanticUserError`` raised on a failed rebuild. One deliberate
        # nuance: the half-initialized path names the *requested* attribute, while
        # upstream >= 2.14.2 would surface the slot it tried to read -- a
        # difference reachable only mid-copy/unpickle, where the unpickler probe
        # suppresses the error anyway.
        for slot in slots:
            try:
                object.__getattribute__(self, slot)
            except AttributeError:
                raise AttributeError(item) from None
        return original(self, item)

    _safe_mock_getattr._twinkle_safe = True
    mock_cls.__getattr__ = _safe_mock_getattr
    logger.debug('Applied the pydantic MockValSer unpickle guard.')


for _apply in (_apply_state_guard, _apply_mock_val_ser_guard):
    try:
        _apply()
    except ImportError as e:
        # Without the integration the corresponding half-built instances never
        # exist either; warn loudly enough to diagnose a dependency rename
        # instead of rediscovering the recursion it used to cause.
        logger.warning('[server-compat] %s skipped: optional integration unavailable (%r)', _apply.__name__, e)

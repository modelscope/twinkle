# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row 12-S-2: _join_async_save seals EVERY lease even after the first seal raises.

Kills: 12-S-2 -- a rank that stopped at the first failed seal left its peers waiting in the next
collective. Reverse: break the loop on the first exception and the second-seal assertion goes red.
"""
from concurrent.futures import Future

import pytest

from twinkle.model.transformers.transformers import TransformersModel
from twinkle.utils.storage import LocalDiskStorage, WriteLease


class _RecordingLease(WriteLease):

    def __init__(self, name, fail=False):
        super().__init__(path='/nonexistent-' + name, target='/nonexistent-target',
                         storage=LocalDiskStorage())
        self.name = name
        self.fail = fail
        self.sealed_with = 'not-sealed'

    def seal(self, error=None):
        self.sealed_with = error
        if self.fail:
            raise RuntimeError(f'{self.name} seal failed')


def _model():
    model = TransformersModel.__new__(TransformersModel)
    model._pending_write_leases = None
    model._async_write_future = None
    model._async_write_executor = None
    return model


def test_every_lease_reaches_its_seal_after_the_first_failure():
    model = _model()
    first, second = _RecordingLease('first', fail=True), _RecordingLease('second')
    model._pending_write_leases = [first, second]
    with pytest.raises(RuntimeError, match='first seal failed'):
        model._join_async_save()
    assert first.sealed_with is None
    # the second seal still ran, carrying the first failure so every rank learns the save is broken
    assert isinstance(second.sealed_with, RuntimeError)
    assert str(second.sealed_with) == 'first seal failed'
    assert model._pending_write_leases is None


def test_a_failed_write_future_is_carried_into_every_seal():
    model = _model()
    failed = Future()
    failed.set_exception(RuntimeError('upload died'))
    model._async_write_future = failed
    first, second = _RecordingLease('first'), _RecordingLease('second')
    model._pending_write_leases = [first, second]
    with pytest.raises(RuntimeError, match='upload died'):
        model._join_async_save()
    assert isinstance(first.sealed_with, RuntimeError) and str(first.sealed_with) == 'upload died'
    assert isinstance(second.sealed_with, RuntimeError) and str(second.sealed_with) == 'upload died'
    assert model._async_write_future is None


def test_join_without_pending_work_is_a_noop():
    model = _model()
    model._join_async_save()
    assert model._pending_write_leases is None

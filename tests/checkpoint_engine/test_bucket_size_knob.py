# Copyright (c) ModelScope Contributors. All rights reserved.
"""TWINKLE_CHECKPOINT_BUCKET_MB knob for the full-sync transport bucket; the IPC branch keeps its 512 MB default unless the class default was overridden or the knob is set."""

import pytest

from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin

MB = 1024 * 1024
DEFAULT = 3072 << 20
IPC_DEFAULT = 512 << 20
ENV = 'TWINKLE_CHECKPOINT_BUCKET_MB'


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _mixin(backend):
    m = CheckpointEngineMixin()
    m._checkpoint_engine_backend = backend
    m._checkpoint_engine_key = (backend, 'default')
    return m


@pytest.mark.parametrize('value, expected', [
    (None, DEFAULT),
    ('', DEFAULT),
    ('4608', 4608 * MB),
    ('1', MB),
])
def test_resolve_bucket_size(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert CheckpointEngineMixin()._resolve_bucket_size() == expected


@pytest.mark.parametrize('value', ['0', '-5', 'abc'])
def test_resolve_bucket_size_rejects_bad(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError):
        CheckpointEngineMixin()._resolve_bucket_size()


@pytest.mark.parametrize('value, expected', [(None, DEFAULT), ('4608', 4608 * MB)])
def test_nccl_branch_uses_resolver(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(ENV, value)
    engine = _mixin('nccl')._get_or_create_checkpoint_engine()
    assert engine.bucket_size == expected


@pytest.mark.parametrize('value, expected', [(None, IPC_DEFAULT), ('4608', 4608 * MB)])
def test_ipc_branch_override_gate(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(ENV, value)
    engine = _mixin('ipc')._get_or_create_checkpoint_engine()
    assert engine.bucket_size == expected


def test_ipc_branch_honors_subclass_override():
    class Sub(CheckpointEngineMixin):
        _bucket_size = 1024 << 20

    m = Sub()
    m._checkpoint_engine_backend = 'ipc'
    m._checkpoint_engine_key = ('ipc', 'default')
    engine = m._get_or_create_checkpoint_engine()
    assert engine.bucket_size == 1024 * MB
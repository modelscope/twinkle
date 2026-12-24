# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every object collective goes through Platform.resolve_object_collective_group: HCCL cannot carry
Python objects, so the default device group hangs on NPU; None means the default group is fine."""
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from twinkle import Platform
from twinkle.model.base import TrainableModel
from twinkle.utils.storage import WriteLease

MESH = object()
GROUP = object()


class _BareTrainableModel(TrainableModel):
    """``TrainableModel`` is an ABC, so ``TrainableModel.__new__(TrainableModel)`` raises
    ``TypeError`` (it did already when this file was added). The two methods under test are
    concrete; a test-local subclass with the abstract surface cleared runs their real bodies
    without a backend. Nothing about the code under test is stubbed here."""


# ABCMeta recomputes __abstractmethods__ at class creation, so it is cleared afterwards.
_BareTrainableModel.__abstractmethods__ = frozenset()


@pytest.fixture
def one_rank(monkeypatch):
    """A initialised process group of one rank whose object collectives are recorded, never run."""
    collectives, platforms = [], []

    def all_gather_object(tensor_list, obj, group=None):
        collectives.append({'group': group, 'obj': obj})
        tensor_list[0] = obj

    def resolve(mesh):
        platforms.append(mesh)
        return GROUP

    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 1)
    monkeypatch.setattr(dist, 'all_gather_object', all_gather_object)
    monkeypatch.setattr(Platform, 'get_platform', staticmethod(lambda: SimpleNamespace(
        resolve_object_collective_group=resolve)))
    return collectives, platforms


def test_gather_outcome_uses_platform_group(one_rank, monkeypatch):
    """``WriteLease.gather_outcome``: the cross-rank checkpoint-write outcome exchange. The platform is asked;
    where it narrows to a subgroup, a save still needs every rank, so it runs over a Gloo group of the whole job."""
    from twinkle.utils import storage
    collectives, platforms = one_rank
    made = []
    monkeypatch.setattr(storage, '_SAVE_GROUP', None)
    monkeypatch.setattr(dist, 'new_group', lambda *args, **kwargs: made.append((args, kwargs)) or 'every-rank')
    assert WriteLease.gather_outcome(None) is None
    assert WriteLease.gather_outcome(None) is None
    assert platforms == [None, None]  # no device mesh on this path: the platform answers for the whole job
    assert made == [((), {'backend': 'gloo'})]  # made once, over every rank (no ranks= subset)
    assert collectives == [{'group': 'every-rank', 'obj': (False, None)}] * 2


def test_gather_outcome_keeps_the_default_group_when_the_platform_does(one_rank, monkeypatch):
    collectives, platforms = one_rank
    monkeypatch.setattr(Platform, 'get_platform', staticmethod(lambda: SimpleNamespace(
        resolve_object_collective_group=lambda mesh: platforms.append(mesh))))
    assert WriteLease.gather_outcome(None) is None
    assert collectives == [{'group': None, 'obj': (False, None)}]


def test_task_head_temperatures_uses_platform_group(one_rank, monkeypatch):
    """``task_head_temperatures``: the head-temperature exchange every rank takes part in."""
    collectives, platforms = one_rank
    monkeypatch.setattr(TrainableModel, '_prepare_task_head_temperatures',
                        lambda self, adapter_name, update: ({'default': 1.0}, []))
    model = _BareTrainableModel()
    model.device_mesh = MESH
    assert model.task_head_temperatures() == {'default': 1.0}
    assert platforms == [MESH]
    assert collectives == [{'group': GROUP, 'obj': (None, {'default': 1.0})}]


def test_lend_headroom_uses_platform_group(one_rank, monkeypatch):
    """``lend_headroom``: the minimum free-memory share across the model's ranks."""
    collectives, platforms = one_rank
    monkeypatch.setattr('twinkle.model.offload.release_caching_allocator', lambda *args, **kwargs: None)
    monkeypatch.setattr(Platform, 'mem_get_info', staticmethod(lambda *args, **kwargs: (50, 100)))
    model = _BareTrainableModel()
    model.device_mesh = MESH
    assert model.lend_headroom(0.2) == pytest.approx(0.3)
    assert platforms == [MESH]
    assert collectives == [{'group': GROUP, 'obj': pytest.approx(0.3)}]


def test_without_a_process_group_nothing_collects(monkeypatch):
    """Control: single-process runs keep the local answer and touch neither the platform nor a collective."""
    calls = []
    monkeypatch.setattr(dist, 'is_initialized', lambda: False)
    monkeypatch.setattr(dist, 'all_gather_object', lambda *args, **kwargs: calls.append(args))
    assert WriteLease.gather_outcome(None) is None and not calls

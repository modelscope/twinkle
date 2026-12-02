# Copyright (c) ModelScope Contributors. All rights reserved.
"""Calibration buffers must follow the tenant through reuse and checkpoint restore."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from twinkle.model.base import TrainableModel
from twinkle.model.multi_lora import MultiLoraTaskHeadSlots


def _head():
    head = nn.Linear(2, 2)
    head.register_buffer('temperature', torch.tensor([1., 2.]), persistent=False)
    return head


def _write(tensor, value):
    tensor.copy_(value.to(tensor))


def test_released_head_restores_nonpersistent_calibration():
    slots, host = MultiLoraTaskHeadSlots(2, decision_loader=('family', 'Loader')), nn.Module()
    slots.build(host, {'decision': _head})
    slots.bind('a', host, 'decision')
    slots.bind('b', host, 'decision')
    a, b = host.task_heads['a'], host.task_heads['b']
    temperature = a.temperature
    a.temperature.fill_(9)
    slots.release('a', host, _write)
    slots.bind('c', host, 'decision')
    assert host.task_heads['c'].temperature is temperature
    torch.testing.assert_close(temperature, torch.tensor([1., 2.]))
    torch.testing.assert_close(b.temperature, torch.tensor([1., 2.]))


def test_calibrated_checkpoint_moves_to_another_slot():
    slots, host = MultiLoraTaskHeadSlots(2, decision_loader=('family', 'Loader')), nn.Module()
    slots.build(host, {'decision': _head})
    slots.bind('a', host, 'decision')
    host.task_heads['a'].temperature.fill_(7)
    saved = slots.export_state('a', host, lambda tensor: tensor)
    slots.release('a', host, _write)
    slots.bind('b', host, 'decision')
    slots.bind('a', host, 'decision')
    assert slots.bindings['a'] == 1
    slots.import_state('a', host, saved, _write)
    torch.testing.assert_close(host.task_heads['a'].temperature, torch.full((2,), 7.))
    torch.testing.assert_close(host.task_heads['b'].temperature, torch.tensor([1., 2.]))


def test_single_head_checkpoint_restores_calibration(tmp_path):
    head = _head()
    wrapper = SimpleNamespace(_attached_head=lambda name: head, _task_head_is_master=lambda: True,
                              _task_head_carries_on_this_rank=lambda: True)
    for name in ('_task_head_state', '_restore_task_head_state'):
        setattr(wrapper, name, getattr(TrainableModel, name).__get__(wrapper))
    head.temperature.fill_(5)
    TrainableModel._save_task_head_checkpoint(wrapper, str(tmp_path), None)
    head.temperature.zero_()
    TrainableModel._load_task_head_checkpoint(wrapper, str(tmp_path), None)
    torch.testing.assert_close(head.temperature, torch.full((2,), 5.))


def test_bad_buffer_shape_rejected_before_any_tensor_changes():
    slots, host = MultiLoraTaskHeadSlots(1, decision_loader=('family', 'Loader')), nn.Module()
    slots.build(host, {'decision': _head})
    slots.bind('a', host, 'decision')
    head = host.task_heads['a']
    before = head.weight.detach().clone()
    state = slots.export_state('a', host, lambda tensor: tensor)
    state['task_head.weight'].fill_(99)
    state['task_head.temperature'] = torch.ones(3)
    with pytest.raises(ValueError, match='shape'):
        slots.import_state('a', host, state, _write)
    torch.testing.assert_close(head.weight, before)


@pytest.mark.parametrize('capacity', [0, -1, 2.0, True])
def test_label_capacity_must_be_a_positive_integer(capacity):
    with pytest.raises(ValueError, match='max_num_labels'):
        MultiLoraTaskHeadSlots(2, max_num_labels=capacity)


def test_slotless_rank_validates_a_standard_tenant_like_the_slot_owner():
    # A non-last-PP megatron stage never calls build(): its bind must still accept or reject
    # a tenant exactly as the last stage does, or the ranks bind different tenants.
    slots, host = MultiLoraTaskHeadSlots(2, max_num_labels=4), nn.Module()
    slots.bind('a', host, 'seq_cls', num_labels=3)
    assert slots.bindings == {'a': 0} and slots.tenant_labels == {'a': 3}
    assert slots.head_of('a', host) is None
    with pytest.raises(ValueError, match=r'num_labels in \[1, 4\]'):
        slots.bind('b', host, 'reranker', num_labels=5)
    with pytest.raises(ValueError, match='num_labels'):
        slots.bind('b', host, 'seq_cls')  # seq_cls has no task default
    assert 'b' not in slots.bindings


class _RowShardParameter(nn.Parameter):
    """A full-shaped parameter whose ``to_local`` view is its first two rows -- the local
    view a row-sharded (native FSDP) parameter exposes on a rank."""

    def to_local(self):
        return self[:2]


def test_cut_file_lands_on_full_rows_even_when_rows_match_the_local_shard():
    # Standard head at capacity 4, tenant 2, row-sharded so the local view also has 2 rows.
    # A 2-row checkpoint file is a CUT (full-shape write over the initial weights), never a
    # local-shard write that would leave rows 2:3 holding trained garbage. The wrap-time
    # refresh is what stores FULL values for such a parameter.
    from twinkle.module.head import SeqClsHead

    slots, host = MultiLoraTaskHeadSlots(1, max_num_labels=4), nn.Module()
    slots.build(host, {'seq_cls': lambda: SeqClsHead(2, 4)})
    head = host.task_head_slot_0['seq_cls']
    for name, parameter in list(head.named_parameters()):
        parent, _, leaf = name.rpartition('.')
        setattr(head.get_submodule(parent) if parent else head, leaf, _RowShardParameter(parameter.detach()))
    initial = {name: parameter.detach().clone() for name, parameter in head.named_parameters()}
    assert all(saved.shape == value.shape for saved, value in
               zip(slots._initial_weights[0].values(), initial.values()))
    slots.bind('a', host, 'reranker', num_labels=2)
    assert host.task_heads['a'].num_labels == 2
    trained = {name: torch.full_like(value[:2], 7.) for name, value in initial.items()}
    slots.import_state('a', host, {f'task_head.{name}': value for name, value in trained.items()},
                       lambda tensor, value: tensor.copy_(value))
    for name, parameter in head.named_parameters():
        torch.testing.assert_close(parameter[:2], trained[name])
        torch.testing.assert_close(parameter[2:], initial[name][2:])
    # A file whose row count is neither the cut nor the full shape is a shape mismatch
    # (every tensor must be present, or the key check fires first).
    bad = {f'task_head.{name}': value.clone() for name, value in trained.items()}
    bad['task_head.classifier.weight'] = torch.zeros(3, 2)
    with pytest.raises(ValueError, match='shape mismatch'):
        slots.import_state('a', host, bad, lambda tensor, value: None)
    # The export side cuts to the same rows, so save -> load is a stable roundtrip.
    exported = slots.export_state('a', host, lambda tensor: tensor)
    assert all(value.shape[0] == 2 for value in exported.values())


def test_checkpoint_names_strip_the_physical_slot_prefix():
    slots, host = MultiLoraTaskHeadSlots(2), nn.Module()
    slots.bind('a', host, 'seq_cls', num_labels=3)
    prefix = slots.leaf_prefix('a')
    assert prefix == 'task_head_slot_0.seq_cls.'
    name = f'{prefix}classifier.weight'
    assert f'task_head.{name[len(prefix):]}' == 'task_head.classifier.weight'
    # The megatron optimizer filter must match the same prefix and nothing of another slot.
    pattern = slots.optimizer_pattern('a')
    assert pattern.search(name) and not pattern.search('task_head_slot_1.seq_cls.classifier.weight')
    assert slots.leaf_prefix('headless') is None and slots.optimizer_pattern('headless') is None


@pytest.fixture(params=[False, True], ids=['plain', 'sharded'])
def head_model(tmp_path, request):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
    from twinkle.model.transformers.transformers import TransformersModel

    sharded = request.param
    if sharded:
        torch.distributed.init_process_group(
            'gloo', init_method=f'file://{tmp_path / "head-pg"}', rank=0, world_size=1)
    try:
        mesh = init_device_mesh('cpu', (1,)) if sharded else None
        head = nn.Linear(2, 1)
        if sharded:
            for name, parameter in list(head.named_parameters()):
                setattr(head, name, nn.Parameter(distribute_tensor(parameter.detach(), mesh, [Shard(0)])))
        host = nn.Module()
        host.task_head = head
        model = object.__new__(TransformersModel)
        model.__dict__['model'] = host
        model.strategy = NativeFSDPStrategy(device_mesh=mesh, enable_ep=False)
        yield model, head
    finally:
        if sharded:
            torch.distributed.destroy_process_group()


@pytest.mark.parametrize('persistent', [False, True])
def test_head_checkpoint_restores_buffers_and_keeps_parameters(head_model, persistent):
    from torch.distributed.tensor import DTensor

    model, head = head_model
    head.register_buffer('calibration', torch.tensor([7.0]), persistent=persistent)
    parameters = dict(head.named_parameters())
    state = model._task_head_state('')
    assert set(state) == {'task_head.weight', 'task_head.bias', 'task_head.calibration'}
    assert all(not isinstance(value, DTensor) and value.device.type == 'cpu' for value in state.values())
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head.calibration.zero_()
    model._restore_task_head_state('', state)
    for name, parameter in head.named_parameters():
        assert parameter is parameters[name]
        value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        torch.testing.assert_close(value, state[f'task_head.{name}'])
    torch.testing.assert_close(head.calibration, torch.tensor([7.0]))


@pytest.mark.parametrize('persistent', [False, True])
def test_head_loads_legacy_parameters_without_changing_calibration(head_model, persistent):
    from torch.distributed.tensor import DTensor

    model, head = head_model
    head.register_buffer('calibration', torch.tensor([7.0]), persistent=persistent)
    legacy = {key: torch.full_like(value, 3.0) for key, value in model._task_head_state('').items()
              if key != 'task_head.calibration'}
    model._restore_task_head_state('', legacy)
    for parameter in head.parameters():
        value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        torch.testing.assert_close(value, torch.full_like(value, 3.0))
    torch.testing.assert_close(head.calibration, torch.tensor([7.0]))


def test_head_rejects_bad_buffer_shape_before_loading_parameters(head_model):
    model, head = head_model
    head.register_buffer('calibration', torch.tensor([7.0]), persistent=False)
    before = model._task_head_state('')
    state = {key: value.clone() for key, value in before.items()}
    state['task_head.weight'].fill_(99)
    state['task_head.calibration'] = torch.ones(3)
    with pytest.raises(ValueError, match='shape'):
        model._restore_task_head_state('', state)
    after = model._task_head_state('')
    for key, value in before.items():
        torch.testing.assert_close(after[key], value)

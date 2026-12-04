# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 12-S-3 (_no_sync_context descends to the FSDP root) and 10-F-1 (local state dict views).

Kills: 12-S-3 -- the gate required the TOP object to be an FSDPModule; a PeftModel top fell to
nullcontext and every micro-batch reduce-scattered. Reverse: restore the top-level-only gate and
the wrapper / PeftModel cases go red.
Kills: 10-F-1 -- the EMA receiver needs LIVE local shards named chunk{i}.<param>; a gathered copy
or an HF-renamed dict breaks the blend. Reverse: return detached copies and the live-view
assertion goes red.
"""
import os
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
from torch import nn

from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
from twinkle.model.transformers.transformers import _no_sync_context


@pytest.fixture(scope='module')
def _pg(tmp_path_factory):
    init_file = tmp_path_factory.mktemp('f17_fsdp') / 'init'
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29531'
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _fsdp_linear():
    from torch.distributed.fsdp import fully_shard
    linear = nn.Linear(4, 4)
    fully_shard(linear)
    return linear


def _sync_flags(module):
    from torch.distributed.fsdp import FSDPModule
    flags = []
    for m in module.modules():
        if isinstance(m, FSDPModule):
            state = m._get_fsdp_state()
            groups = getattr(state, '_fsdp_param_groups', None)
            if groups is None:
                group = state._fsdp_param_group
                groups = (group,) if group is not None else ()
            flags.extend((g.reduce_grads, g.all_reduce_grads) for g in groups)
    return flags


def test_no_sync_descends_through_a_non_fsdp_wrapper(_pg):
    from contextlib import nullcontext
    inner = _fsdp_linear()
    wrapper = nn.Module()
    wrapper.inner = inner
    ctx = _no_sync_context(wrapper, should_sync=False)
    assert not isinstance(ctx, nullcontext)
    before = _sync_flags(inner)
    with ctx:
        assert _sync_flags(inner) == [(False, False)] * len(before)
    assert _sync_flags(inner) == before


def test_no_sync_descends_through_a_peft_top(_pg):
    peft = pytest.importorskip('peft')
    from contextlib import nullcontext
    base = nn.Module()
    base.linear = nn.Linear(4, 4)
    from torch.distributed.fsdp import fully_shard, FSDPModule
    fully_shard(base.linear)
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=['linear']))
    assert not isinstance(model, FSDPModule)  # the top is the wrapper, not the FSDP root
    ctx = _no_sync_context(model, should_sync=False)
    assert not isinstance(ctx, nullcontext)
    with ctx:
        assert all(flag == (False, False) for flag in _sync_flags(model))


def test_no_sync_stays_null_for_none_sync_and_plain_models(_pg):
    from contextlib import nullcontext
    assert isinstance(_no_sync_context(None, should_sync=False), nullcontext)
    assert isinstance(_no_sync_context(object(), should_sync=False), nullcontext)
    assert isinstance(_no_sync_context(nn.Linear(2, 2), should_sync=False), nullcontext)
    inner = _fsdp_linear()
    assert isinstance(_no_sync_context(inner, should_sync=True), nullcontext)


def test_megatron_local_state_dict_names_chunks_and_keeps_live_views():
    megatron = pytest.importorskip('megatron.core')  # noqa: F841
    from twinkle.model.megatron.megatron import MegatronModel
    chunk0, chunk1 = nn.Linear(3, 3), nn.Linear(3, 3)
    model = MegatronModel.__new__(MegatronModel)
    model.model = object()
    model.strategy = NS(unwrap_model=lambda m: [chunk0, chunk1])
    state = model._get_local_state_dict()
    assert set(state) == {'chunk0.weight', 'chunk0.bias', 'chunk1.weight', 'chunk1.bias'}
    # live view: writing through the returned tensor moves the parameter itself
    state['chunk0.weight'].add_(1.0)
    torch.testing.assert_close(chunk0.weight.detach(), state['chunk0.weight'])
    assert state['chunk1.bias'] is chunk1.bias.data or torch.equal(state['chunk1.bias'], chunk1.bias.data)


def test_transformers_local_state_dict_is_a_live_view():
    from twinkle.model.transformers.transformers import TransformersModel
    inner = nn.Linear(3, 3)
    model = TransformersModel.__new__(TransformersModel)
    model.model = object()
    model.strategy = NS(unwrap_model=lambda m: inner)
    state = model._get_local_state_dict()
    assert set(state) == {'weight', 'bias'}
    state['weight'].zero_()
    assert torch.count_nonzero(inner.weight.detach()) == 0


def test_base_mixin_fails_loudly_without_a_local_shard_holder():
    holder = CheckpointEngineMixin.__new__(CheckpointEngineMixin)
    with pytest.raises(NotImplementedError, match='local weight shards'):
        holder._get_local_state_dict()

# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 16-D-3 (mixed layouts refuse), 16-S-1 / W-1 (rpc timeout literal + separation + warm).

Kills: 16-D-3 -- a partly colocated replica set used to reach NCCL and die on "Duplicate GPU".
Reverse: drop the shared-device raise and the ValueError assertion goes red.
Kills: 16-S-1 / W-1 -- creation and RPC timeouts used to share one attribute, and the full
backend had no bound. Reverse: write the creation attribute in _rpc_timeouts / drop the 3600
default and the corresponding assertion goes red.
"""
import ast
import pathlib
import threading
from types import SimpleNamespace as NS

import pytest
from torch import nn

from twinkle.checkpoint_engine.manager import CheckpointEngineManager, FULL_SYNC_RPC_TIMEOUT


def _manager(devices, replicas):
    manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
    manager.mode = 'standalone'
    manager.rpc_timeout = None
    manager.backend = 'nccl'
    manager.backend_cls = NS(backend_name='nccl')
    manager.sync_backend = 'full'
    manager.channel = 'main'
    manager._sync_lock = threading.RLock()
    manager.model = NS(direct_weight_sync_device=lambda: list(devices))
    manager.sampler = NS()
    sub = NS(direct_weight_sync_metadata=lambda: [
        [{'device_uuid': uuid, 'endpoint': str(i)} for i, uuid in enumerate(replicas)]
    ])
    return manager, sub


def test_mixed_layout_replicas_are_refused_with_the_reason():
    manager, sub = _manager(['cuda0', 'cuda1'], ['cuda0', 'cuda9'])
    with pytest.raises(ValueError, match='mix layouts'):
        manager._warm_colocated_ipc(sub, 'warm-channel')


def test_fully_distinct_replicas_decline_ipc_without_raising():
    manager, sub = _manager(['cuda0', 'cuda1'], ['cuda8', 'cuda9'])
    assert manager._warm_colocated_ipc(sub, 'warm-channel') is False


def test_full_backend_default_rpc_timeout_is_one_hour_literal():
    # Independent oracle: the literal 3600 s, not the product constant.
    assert FULL_SYNC_RPC_TIMEOUT == 3600.0
    from tests.checkpoint_engine.test_delta_manager import manager_pair
    manager, _, _ = manager_pair(sync_backend='full')
    assert manager.rpc_timeout == 3600.0
    assert manager_pair(sync_backend='full', rpc_timeout=99)[0].rpc_timeout == 99


def test_rpc_narrowing_never_touches_the_creation_timeout():
    manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
    manager.model = nn.Module.__new__(nn.Module)
    manager.sampler = NS()
    manager.mode = 'standalone'
    manager.rpc_timeout = 30
    for actor in (manager.model, manager.sampler):
        actor._ray_get_timeout = 5
        actor._creation_timeout = 5
    sub = NS(_ray_get_timeout=5, _creation_timeout=5)
    with manager._rpc_timeouts(sub):
        for actor in (manager.model, manager.sampler, sub):
            assert actor._ray_get_timeout == 30
            assert actor._creation_timeout == 5
    for actor in (manager.model, manager.sampler, sub):
        assert actor._ray_get_timeout == 5
        assert actor._creation_timeout == 5


def test_sync_entries_including_warm_hold_the_rpc_bound():
    source = (pathlib.Path(__file__).resolve().parents[2] / 'src' / 'twinkle' /
              'checkpoint_engine' / 'manager.py').read_text()
    tree = ast.parse(source)
    manager_cls = next(node for node in ast.walk(tree)
                       if isinstance(node, ast.ClassDef) and node.name == 'CheckpointEngineManager')
    entries = {}
    for node in manager_cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('warm', 'sync_weights', 'sync_ema', 'close'):
            holds = any(
                isinstance(item, ast.With) and any(
                    isinstance(ctx.context_expr, ast.Call) and isinstance(ctx.context_expr.func, ast.Attribute)
                    and ctx.context_expr.func.attr == '_rpc_timeouts'
                    for ctx in item.items)
                for item in ast.walk(node))
            entries[node.name] = holds
    assert 'warm' in entries and 'sync_weights' in entries
    for name, holds in entries.items():
        assert holds, f'{name} does not run under _rpc_timeouts'

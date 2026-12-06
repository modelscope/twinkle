# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from twinkle_server.model.app import MODEL_SELECTOR, ModelManagement


class _CapacityState:

    def __init__(self) -> None:
        self.capacities: dict[str, int] = {}
        self.last_seen: set[str] = set()

    async def register_replica(self, replica_id: str, max_loras: int) -> None:
        self.capacities[replica_id] = max_loras

    async def unregister_replica(self, replica_id: str) -> None:
        self.capacities.pop(replica_id, None)
        self.last_seen.discard(replica_id)

    async def touch_replica_last_seen(self, replica_id: str) -> None:
        self.last_seen.add(replica_id)

    async def get_capacity_info(self) -> dict[str, int]:
        max_loras = sum(self.capacities.values())
        return {'max_loras': max_loras, 'used_loras': 0, 'free_loras': max_loras}


def _make_lifecycle_manager(state: _CapacityState, replica_id: str, max_loras: int) -> ModelManagement:
    manager = ModelManagement.__new__(ModelManagement)
    manager.state = state
    manager.replica_id = replica_id
    manager.max_loras = max_loras
    manager.train_mode = 'lora'
    manager._replica_registered = False
    manager.data_plane = SimpleNamespace(close=AsyncMock())
    manager.shutdown_task_queue = AsyncMock()
    return manager


@pytest.mark.asyncio
async def test_replica_lifecycle_updates_shared_capacity() -> None:
    state = _CapacityState()
    first = _make_lifecycle_manager(state, 'replica-1', 3)
    second = _make_lifecycle_manager(state, 'replica-2', 3)

    await first._register_replica_on_startup()
    assert await state.get_capacity_info() == {'max_loras': 3, 'used_loras': 0, 'free_loras': 3}
    assert state.last_seen == {'replica-1'}

    await second._register_replica_on_startup()
    assert await state.get_capacity_info() == {'max_loras': 6, 'used_loras': 0, 'free_loras': 6}

    await second.shutdown()
    # Only the owner retires capacity after confirming the GPU workers stopped.
    assert await state.get_capacity_info() == {'max_loras': 6, 'used_loras': 0, 'free_loras': 6}
    await state.unregister_replica(second.replica_id)
    assert await state.get_capacity_info() == {'max_loras': 3, 'used_loras': 0, 'free_loras': 3}


@pytest.mark.asyncio
async def test_deferred_startup_registers_replica_before_ready() -> None:
    # The constructor is synchronous (Ray Serve cannot await __init__); the startup body runs
    # once on the FIRST awaited instance method (check_health), and must register the replica's
    # capacity before Serve marks the replica ready. A second probe must not re-register.
    state = SimpleNamespace(register_replica=AsyncMock(), touch_replica_last_seen=AsyncMock())
    manager = ModelManagement.__new__(ModelManagement)
    manager._task_queue_config = SimpleNamespace(effective_execution_timeout=1800.0)

    # ce049f27 (#423) made _complete_startup read device_group.device_type to gate
    # gpu_devices (platform-only device access); the real DeviceGroup dataclass
    # declares device_type, so the stand-in must carry it too.
    with patch('twinkle_server.model.app.DeviceGroup',
               return_value=SimpleNamespace(name='group', device_type='cuda')), \
         patch('twinkle_server.model.app.init_twinkle_runtime', return_value=None), \
         patch.object(MODEL_SELECTOR, 'construct', return_value=MagicMock()), \
         patch('twinkle_server.model.app.get_server_state', return_value=state), \
         patch('twinkle_server.data_plane.DataPlaneProxy', return_value=MagicMock()), \
         patch.object(ModelManagement, '_init_task_queue'), \
         patch.object(ModelManagement, 'initialize_training_runtime', new_callable=AsyncMock), \
         patch.object(ModelManagement, 'wait_for_training_workers', new_callable=AsyncMock):
        ModelManagement.__init__(
            manager,
            model_id='model',
            nproc_per_node=1,
            device_group={'name': 'group'},
            device_mesh={},
            backend='mock',
            max_loras=3,
            training_context={'instance_id': 'replica-1', 'epoch': 'epoch', 'namespace': 'test',
                              'registry_name': 'test', 'controller_name': 'test'},
            placement_group=None,
            allocation_devices=[],
        )
        assert manager._startup_async_done is False
        state.register_replica.assert_not_awaited()
        await manager.check_health()
        await manager.check_health()

    state.register_replica.assert_awaited_once_with('replica-1', 3)
    state.touch_replica_last_seen.assert_awaited_once_with('replica-1')
    assert manager._replica_registered is True

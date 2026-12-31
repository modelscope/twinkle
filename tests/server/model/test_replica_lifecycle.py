# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.server.state.fake_backend import FakeBackend
from tests.server.training.helpers import create, request, setup
from twinkle_server.config.training import TrainingConfig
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
@pytest.mark.parametrize('can_remove', [True, False])
async def test_deferred_startup_registers_replica_before_ready(can_remove) -> None:
    # Sync constructor; startup runs once on the first awaited method (check_health),
    # registering capacity before Serve readiness; a second probe must not re-register.
    state = SimpleNamespace(register_replica=AsyncMock(), touch_replica_last_seen=AsyncMock())
    manager = ModelManagement.__new__(ModelManagement)
    manager._training_controller = MagicMock()
    manager._training_controller.mark_single_adapter.remote = AsyncMock()
    model = SimpleNamespace(remove_adapter=MagicMock()) if can_remove else SimpleNamespace()
    manager._task_queue_config = SimpleNamespace(effective_execution_timeout=1800.0)

    # _complete_startup reads device_group.device_type, so the DeviceGroup stand-in
    # must declare device_type like the real dataclass.
    with patch('twinkle_server.model.app.DeviceGroup',
               return_value=SimpleNamespace(name='group', device_type='cuda')), \
         patch('twinkle_server.model.app.init_twinkle_runtime', return_value=None), \
         patch.object(MODEL_SELECTOR, 'construct', return_value=model), \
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

    state.register_replica.assert_awaited_once_with('replica-1', 3 if can_remove else 1)
    marker = manager._training_controller.mark_single_adapter.remote
    if can_remove:
        marker.assert_not_awaited()
    else:
        marker.assert_awaited_once_with('replica-1', 'epoch')
    state.touch_replica_last_seen.assert_awaited_once_with('replica-1')
    assert manager._replica_registered is True


@pytest.mark.asyncio
@pytest.mark.parametrize('single_adapter', [True, False])
async def test_custom_lora_only_shares_and_reuses_instances_with_adapter_removal(single_adapter):
    controller, state, runtime, clock = await setup(max_replicas=1, backend=FakeBackend())
    raw = controller.config.model_dump()
    raw['models'][0]['backend'] = 'transformers'
    raw['models'][0]['config'].update(min_replicas=1, model_cls='custom:Model')
    controller.config = TrainingConfig.model_validate(raw)

    async def deploy(instance, spec):
        await controller.register_runtime(instance.instance_id, controller.epoch, 'custom')
        if single_adapter:
            await controller.mark_single_adapter(instance.instance_id, controller.epoch)

    runtime.deploy = deploy
    await controller.sweep()
    instance = next(iter(controller.instances.values()))
    first = await controller.create(request(1))
    blocked = await controller.create(request(2))
    await controller.wait_for_jobs()
    assert (await state.get_future(blocked['request_id']))['failure']['reason_code'] == 'capacity_unavailable'
    identity = (await state.get_future(first['request_id']))['result']['training_id']
    if single_adapter:
        blocked = await controller.create(request(3))
        assert (await state.get_future(blocked['request_id']))['failure']['reason_code'] == 'capacity_unavailable'
        runtime.release_training = AsyncMock()
        await controller.release(identity, 'owner')
        runtime.release_training.assert_not_awaited()
        assert instance.state == 'STOPPED' and instance.failure is None
        assert controller.trainings[identity].state == 'RELEASED'
        clock.now += 60
        await controller.sweep()
        await controller.wait_for_jobs()
        new = await create(controller, state, 4)
        assert controller.trainings[new].instance_id != instance.instance_id
    else:
        other = await create(controller, state, 3)
        await controller.release(identity, 'owner')
        assert instance.state == 'READY' and instance.training_ids == [other]
    await controller.shutdown()

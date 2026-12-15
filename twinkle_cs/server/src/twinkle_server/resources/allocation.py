# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single-node device allocation; only the resource owner removes placement groups."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from twinkle_server.exceptions import RequestRejectedError, ResourceReleaseError
from twinkle_server.telemetry.correlation import telemetry_node

from twinkle import Platform
from twinkle.infra._ray.resource_manager import NodeAllocation, _gpu_placement_group_cpus


class CapacityUnavailableError(RequestRejectedError):
    error_code = 409


@dataclass(frozen=True)
class DeviceAllocation:
    name: str
    placement_group_id: str
    node_id: str | None
    devices: tuple[str, ...]
    node_name: str | None
    nodes: tuple[NodeAllocation, ...] = ()


def _probe_allocation(resource: str, device_type: str, bundle_index: int, count: int):
    import os
    import ray

    context = ray.get_runtime_context()
    if resource == 'CPU':
        devices = range(count)
    else:
        env = os.environ.get(Platform.get_platform(device_type).visible_device_env())
        devices = env.split(',') if env else context.get_accelerator_ids().get(resource, [])
    return NodeAllocation(bundle_index, context.get_node_id(), ray.util.get_node_ip_address(), telemetry_node(),
                          tuple(str(device) for device in devices))


class DevicePool:

    def __init__(self, namespace: str, *, allocation_timeout: float, shutdown_timeout: float):
        self.namespace = namespace
        self.allocation_timeout = allocation_timeout
        self.shutdown_timeout = shutdown_timeout
        self._creating = {}

    def name(self, epoch: str, instance_id: str) -> str:
        return f'resources-{self.namespace}-{epoch}-{instance_id}'

    @staticmethod
    def _create_group(resource, count, name, node_selector=None, num_nodes=1):
        import ray
        from ray.util.placement_group import placement_group

        candidates = [node for node in ray.nodes() if node.get('Alive') and node['Resources'].get(resource, 0) >= count]
        if not candidates and num_nodes == 1:
            raise CapacityUnavailableError(f'No single-node allocation available for {count} {resource} devices')
        if len(candidates) < num_nodes:
            raise CapacityUnavailableError(
                f'Need {num_nodes} Ray nodes with {count} {resource} each, found {len(candidates)}')
        # The aggregate free-resource snapshot can lag a confirmed group removal.
        # pg.ready() is the allocation witness and is bounded by allocate().
        cpus = min(_gpu_placement_group_cpus(int(node['Resources'].get('CPU', 0)), count) for node in candidates)
        bundle = {resource: count, 'CPU': count if resource == 'CPU' else cpus}
        return placement_group(
            [bundle.copy() for _ in range(num_nodes)],
            strategy='STRICT_SPREAD' if num_nodes > 1 else 'STRICT_PACK',
            name=name,
            bundle_label_selector=[node_selector] * num_nodes if node_selector else None,
        )

    async def allocate(
        self,
        num_devices: int,
        device_type: str,
        epoch: str,
        instance_id: str,
        *,
        node_selector: dict[str, str] | None = None,
        num_nodes: int = 1,
    ) -> DeviceAllocation:
        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        if type(num_devices) is not int or num_devices <= 0:
            raise ValueError('num_devices must be a positive integer')
        if type(num_nodes) is not int or num_nodes <= 0 or num_devices % num_nodes:
            raise ValueError('num_nodes must be positive and evenly divide num_devices')
        resource = 'CPU' if device_type == 'cpu' else Platform.get_platform(device_type).ray_device_type()
        count = num_devices // num_nodes
        name = self.name(epoch, instance_id)
        creating = asyncio.create_task(
            asyncio.to_thread(self._create_group, resource, count, name, node_selector, num_nodes))
        self._creating[name] = creating
        try:
            try:
                async with asyncio.timeout(self.allocation_timeout):
                    pg = await asyncio.shield(creating)
                    await pg.ready()
            except TimeoutError as exc:
                raise CapacityUnavailableError(
                    f'Allocation of {num_nodes} node(s) with {count} {resource} each timed out.') from exc
            options = {'num_cpus': 0.01}
            if resource == 'GPU':
                options['num_gpus'] = count
            elif resource != 'CPU':
                options['resources'] = {resource: count}
            probe = ray.remote(_probe_allocation)
            probes = []
            for index in range(num_nodes):
                strategy = PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=index)
                probes.append(
                    probe.options(**options, scheduling_strategy=strategy).remote(resource, device_type, index, count))
            nodes = await asyncio.wait_for(asyncio.gather(*probes), self.shutdown_timeout)
            if len({node.node_id for node in nodes}) != num_nodes:
                raise RuntimeError('Ray allocation did not span the requested number of nodes')
            for node in nodes:
                if len(node.devices) != count or len(set(node.devices)) != count:
                    raise RuntimeError('Ray allocation did not return the requested unique device IDs per node')
            if num_nodes == 1:
                node = nodes[0]
                return DeviceAllocation(name, pg.id.hex(), node.node_id, node.devices, node.node_name)
            devices = tuple(device for node in nodes for device in node.devices)
            return DeviceAllocation(name, pg.id.hex(), None, devices, None, tuple(nodes))
        except BaseException:
            # Cancellation cannot stop a synchronous GCS create: keep the task owned until removal
            # observes the late result; a close timeout quarantines the instance for a later retry.
            await self.remove(name)
            raise
        finally:
            if creating.done() and self._creating.get(name) is creating:
                self._creating.pop(name)

    async def _finish_creation(self, name):
        creating = self._creating.get(name)
        if creating is None:
            return
        # A failed create has no result to free. A pending create must stay tracked
        # across cancellation, so do not remove it until this await has completed.
        try:
            await asyncio.shield(creating)
        except Exception:
            pass  # A failed create has no allocation result; cancellation remains unsafe.
        if self._creating.get(name) is creating:
            self._creating.pop(name)

    @staticmethod
    async def _find_group(name):
        from ray.util.placement_group import get_placement_group

        try:
            return await asyncio.to_thread(get_placement_group, name)
        except ValueError:
            return None  # A missing named group is already released.

    async def _remove(self, name):
        from ray.util.placement_group import placement_group_table, remove_placement_group

        await self._finish_creation(name)
        pg = await self._find_group(name)
        if pg is None:
            return
        await asyncio.to_thread(remove_placement_group, pg)
        while (await asyncio.to_thread(placement_group_table, pg)).get('state') != 'REMOVED':
            await asyncio.sleep(0.05)

    async def remove(self, name: str) -> None:
        try:
            await asyncio.wait_for(self._remove(name), self.shutdown_timeout)
        except TimeoutError as exc:
            raise TimeoutError(f'Placement group removal was not confirmed: {name}') from exc
        except Exception as exc:
            raise ResourceReleaseError(f'Placement group removal failed: {name}', phase='pg_removal') from exc

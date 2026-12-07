# Copyright (c) ModelScope Contributors. All rights reserved.
"""Exercise single-node admission and multi-node rank placement on real Ray nodes with logical GPUs."""
import asyncio
import json
import os
import ray
import uuid
from ray.cluster_utils import Cluster
from ray.util.placement_group import get_placement_group, placement_group, placement_group_table, remove_placement_group

from twinkle import DeviceGroup
from twinkle.infra._ray.ray_helper import RayHelper
from twinkle.infra._ray.resource_manager import ResourceManager
from twinkle_server.config.training import TrainingConfig
from twinkle_server.resources.allocation import CapacityUnavailableError, DevicePool


class RankProbe:
    def placement(self):
        return (ray.get_runtime_context().get_node_id(), os.environ['CUDA_VISIBLE_DEVICES'],
                int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), os.environ['MASTER_ADDR'])


async def check_multinode(pool):
    allocation = await pool.allocate(4, 'cuda', 'epoch', 'multinode', num_nodes=2)
    try:
        pg = get_placement_group(allocation.name)
        nodes = placement_group_table(pg)['bundles_to_node_id']
        assert nodes[0] != nodes[1]
        group = DeviceGroup(name='model', ranks=4, device_type='cuda')
        RayHelper.resource_manager = ResourceManager.from_allocation(
            group, pg, list(allocation.devices), bundle_node_ips=allocation.bundle_node_ips)
        workers = RayHelper._create_workers(RankProbe, 'model', 'all', instance_id='multinode')
        placements = await asyncio.gather(*(worker.placement.remote() for worker in workers))
        for rank, placement in enumerate(placements):
            assert placement == (nodes[rank // 2], allocation.devices[rank], rank, 4, allocation.bundle_node_ips[0])
        assert len({(node, mask) for node, mask, *_ in placements}) == 4
    finally:
        RayHelper.resource_manager = None
        await pool.remove(allocation.name)


async def main():
    # Synthetic reservations must not inherit a hidden CUDA-device mask.
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    cluster = Cluster()
    occupied = []
    allocated = None
    pool = None
    try:
        cluster.add_node(num_cpus=4, num_gpus=4, resources={'left': 1}, include_dashboard=False, dashboard_port=0)
        cluster.add_node(num_cpus=4, num_gpus=4, resources={'right': 1})
        ray.init(address=cluster.address, namespace='fragmentation_' + uuid.uuid4().hex, log_to_driver=False)
        # Keep fragmentation rejection fast, but allow a cold Ray worker to
        # import the allocation probe before confirming a successful placement.
        pool = DevicePool(ray.get_runtime_context().namespace, allocation_timeout=1, shutdown_timeout=60)
        await check_multinode(pool)
        spec = TrainingConfig(models=[{'name': 'two', 'model_id': 'two', 'backend': 'mock', 'device_type': 'cuda', 'mode': 'full', 'config': {'num_devices': 2, 'device_mesh': {'fsdp_size': 2}}}]).get('two', 'full')
        for marker in ('left', 'right'):
            pg = placement_group([{'GPU': 3, marker: 0.01}], strategy='STRICT_PACK')
            occupied.append(pg)
            await asyncio.wait_for(pg.ready(), 20)
        assert ray.available_resources()['GPU'] == 2
        try:
            await pool.allocate(spec.config.num_devices, spec.device_type, 'epoch', 'fragmented')
        except CapacityUnavailableError:
            pass
        else:
            raise AssertionError('Two nodes with one free GPU each admitted a two-GPU instance')
        groups = placement_group_table().values()
        assert not any(group['name'] == pool.name('epoch', 'fragmented') and group['state'] != 'REMOVED'
                       for group in groups)
        remove_placement_group(occupied[0])
        for _ in range(200):
            if ray.available_resources().get('GPU', 0) == 5:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError('Owned GPU reservation was not released')
        allocated = await pool.allocate(spec.config.num_devices, spec.device_type, 'epoch', 'available')
        assert len(set(allocated.devices)) == 2
        print(
            json.dumps({
                'passed': True,
                'nodes': len(ray.nodes()),
                'fragmented_rejected': True,
                'pending_removed': True,
                'devices': allocated.devices
            }))
    finally:
        try:
            if allocated is not None:
                await pool.remove(allocated.name)
            for pg in occupied:
                remove_placement_group(pg)
        finally:
            ray.shutdown()
            cluster.shutdown()


if __name__ == '__main__':
    asyncio.run(main())

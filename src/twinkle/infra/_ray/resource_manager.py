# Copyright (c) ModelScope Contributors. All rights reserved.

import math
import os
from typing import Dict, List, Optional

from twinkle import DeviceGroup, Platform
from twinkle.utils import get_logger

logger = get_logger()


def _allocation_address() -> str:
    """Read the network address of the node on which an allocation probe actually runs."""
    import ray

    node_id = ray.get_runtime_context().get_node_id()
    for node in ray.nodes():
        if node['NodeID'] == node_id and node['Alive']:
            return node['NodeManagerAddress']
    raise RuntimeError('The allocated node is absent from the live runtime topology.')


def _gpu_placement_group_cpus(node_cpu: int, nproc_per_node: int) -> int:
    """Return the logical CPUs reserved by one GPU placement group."""
    cpus_per_proc = int(os.environ.get('TWINKLE_GPU_PG_CPUS_PER_PROC', 4))
    cpus_per_proc = max(cpus_per_proc, 1)
    required_cpus = max(nproc_per_node * cpus_per_proc, 1)
    node_cap = max(node_cpu // 4, 1)
    return min(required_cpus, node_cap)


def _cpu_placement_group_cap(node_cpu: int) -> int:
    # Leave room for Ray actors outside the placement group, including the registry.
    if node_cpu < 2:
        return 0
    return max(node_cpu // 4, 1)


class ResourceManager:

    @classmethod
    def from_allocation(cls, group: DeviceGroup, placement_group, devices: list[str]):
        """Use an allocation owned by a lifecycle controller, without reserving again.

        Ranks are local to this allocation; devices are the actual Ray-selected IDs.
        The controller owns removal, so this view's destroy method is a no-op.
        """
        import ray
        manager = cls.__new__(cls)
        width = group.gpus_per_worker
        if len(devices) % width:
            raise ValueError('Allocation device count must be divisible by gpus_per_worker')
        manager._external_allocation = True
        ray_address = str(ray.get_runtime_context().gcs_address)
        chunks = [devices[index:index + width] for index in range(0, len(devices), width)]
        ranks = list(range(len(chunks)))
        group.ranks = ranks
        device_groups = {
            group.name: [{
                'gpu_rank': chunk,
                'placement_group': placement_group,
                'ray_address': ray_address
            } for chunk in chunks]
        }
        if (group.device_type or '').upper() == 'CPU':
            device_groups[group.name] = [{
                'placement_group': placement_group,
                'ray_address': ray_address
            } for _ in devices]
        manager._set_views([group], [placement_group], [], {}, device_groups)
        return manager

    @staticmethod
    def infer_nproc_per_node(device_type: str, rank_span: int, nodes=None) -> int:
        """The per-node device stride for a flat physical rank space, read from the Ray cluster.

        Ranks map to (node, device) via ``rank // stride`` / ``rank % stride``. The stride is
        ``min(rank_span, largest per-node device count any alive node reports)``. ``nodes`` is
        ``ray.nodes()`` output (injected for tests).
        """
        if nodes is None:
            import ray
            nodes = ray.nodes()
        per_node = max(
            (int((node.get('Resources') or {}).get(device_type, 0)) for node in nodes if node.get('Alive', True)),
            default=0,
        )
        if per_node <= 0:
            raise ValueError(f'the device plan spans {rank_span} physical ranks, but no alive node of the Ray cluster '
                             f'reports a {device_type}; start Ray on the run\'s nodes with their devices visible.')
        return min(rank_span, per_node)

    def __init__(self, nproc_per_node: Optional[int], ncpu_proc_per_node: int, groups: List[DeviceGroup]):
        # CPU PG sizing: request actual processes * CPUs per process, capped by the node budget;
        # oversized PACK-scheduled CPU PGs can stay pending forever on a scattered cluster.
        cpu_pg_cpus_per_proc = int(os.environ.get('TWINKLE_CPU_PG_CPUS_PER_PROC', 1))
        cpu_pg_cpus_per_proc = max(cpu_pg_cpus_per_proc, 1)

        import ray
        from ray.util.placement_group import PlacementGroup
        all_ranks = []
        shared_groups = []
        last_rank = -1
        cpu_proc_count = 0
        group_names = [group.name for group in groups]
        if len(group_names) != len(set(group_names)):
            raise ValueError(f'DeviceGroup names must be unique, got {group_names}.')
        device_types = {group.device_type.upper() for group in groups} - {'CPU'}
        assert len(device_types) <= 1

        if not device_types:
            # Pure cpu task
            device_type = 'CPU'
        else:
            device_type = next(iter(device_types))
            device_type = Platform.get_platform(device_type).ray_device_type()

        for group in groups:
            ranks = group.ranks
            if (group.device_type or '').upper() == 'CPU':
                if group.shared:
                    raise ValueError(f"CPU DeviceGroup '{group.name}' cannot be shared.")
                assert isinstance(ranks, int), 'CPU group only supports integer ranks'
                cpu_proc_count += ranks
                continue

            if isinstance(ranks, int):
                if group.shared:
                    raise ValueError(
                        f"Shared DeviceGroup '{group.name}' requires explicit physical ranks; got ranks={ranks}.")
                ranks = list(range(last_rank + 1, last_rank + 1 + ranks))
            ranks = list(ranks)
            if not ranks:
                raise ValueError(f"DeviceGroup '{group.name}' must contain at least one rank.")
            group.ranks = ranks
            if group.shared:
                shared_groups.append(group)
                continue
            all_ranks.extend(ranks)
            last_rank = max(last_rank, max(ranks))

        if len(set(all_ranks)) != len(all_ranks):
            raise ValueError('Non-shared DeviceGroup ranks must not overlap.')
        allocated_ranks = set(all_ranks)
        for group in shared_groups:
            missing = sorted(set(group.ranks) - allocated_ranks)
            if missing:
                raise ValueError(f"Shared DeviceGroup '{group.name}' references unallocated physical ranks {missing}; "
                                 'shared ranks must be a subset of non-shared DeviceGroup ranks.')
        if device_type != 'CPU':
            if nproc_per_node is None:
                nproc_per_node = self.infer_nproc_per_node(device_type, max(all_ranks) + 1)
            # Calculate required nodes based on actual node indices spanned by all_ranks
            if all_ranks:
                node_indices = [rank // nproc_per_node for rank in all_ranks]
                self.min_node_idx = min(node_indices)
                self.nnodes = max(node_indices) - self.min_node_idx + 1
            else:
                self.min_node_idx = 0
                self.nnodes = 0
        else:
            self.min_node_idx = 0
            self.nnodes = math.ceil(cpu_proc_count / ncpu_proc_per_node)

        cpu_workers_per_bundle = min(cpu_proc_count, ncpu_proc_per_node)
        # The alive nodes able to host the device bundles and the CPU bundles.
        alive_nodes = [node for node in ray.nodes() if node.get('Alive', True)]
        self.nodes = []
        self.cpu_nodes = []
        for node in alive_nodes:
            resource = node['Resources']
            if device_type != 'CPU':
                node_device_num = int(resource.get(device_type, 0))
                if node_device_num >= nproc_per_node:
                    self.nodes.append(node)
            node_cpu = int(resource.get('CPU', 0))
            if 0 < cpu_workers_per_bundle <= _cpu_placement_group_cap(node_cpu):
                self.cpu_nodes.append(node)

        if device_type == 'CPU':
            self.nodes = self.cpu_nodes
        else:
            assert self.nnodes <= len(self.nodes), (
                f'Not enough resources, required nodes: {self.nnodes}, available: {len(self.nodes)}. '
                f'The device plan allocates physical ranks {sorted(all_ranks)}, which at {nproc_per_node} '
                f'{device_type}(s) per node spans {self.nnodes} node(s); only {len(self.nodes)} alive node(s) '
                f'have at least {nproc_per_node} {device_type}(s) '
                f'(per-node counts: {[int(node["Resources"].get(device_type, 0)) for node in alive_nodes]}). '
                'Give the run more devices, or shrink the group widths -- auxiliary models (reference/teacher/'
                'reward) plan disjoint devices on top of the trainer and sampler.')

        # One placement group per node for the devices, plus the CPU placement groups, then a probe of
        # which devices each group actually owns.
        bundles = []
        cpu_bundles = []

        if device_type != 'CPU':
            for i in range(self.nnodes):
                # TODO not accurate, because placement_group cannot distribute to node same ordered with self.nodes
                node_idx = self.min_node_idx + i
                try:
                    node = self.nodes[node_idx]
                except IndexError:
                    node = self.nodes[0]
                node_cpu = int(node['Resources']['CPU'])
                bundles.append({
                    device_type: nproc_per_node,
                    'CPU': _gpu_placement_group_cpus(node_cpu, nproc_per_node),
                })

        # CPU placement groups: only create when there are actual CPU processes to allocate.
        if cpu_proc_count > 0:
            cpu_nnodes = math.ceil(cpu_proc_count / ncpu_proc_per_node)
            assert cpu_nnodes <= len(self.cpu_nodes), (
                f'Not enough nodes for CPU processes, required nodes: {cpu_nnodes}, '
                f'available CPU nodes: {len(self.cpu_nodes)}. '
                f'The largest bundle needs a CPU budget of at least {cpu_workers_per_bundle} '
                'with at least one CPU left outside the placement group; '
                f'Ray per-node CPU counts: {[int(node["Resources"].get("CPU", 0)) for node in alive_nodes]}.')
            # Prefer nodes that can satisfy the configured reservation over smaller fallbacks.
            largest_cpu_request = cpu_workers_per_bundle * cpu_pg_cpus_per_proc
            self.cpu_nodes.sort(
                key=lambda node: min(_cpu_placement_group_cap(int(node['Resources']['CPU'])), largest_cpu_request),
                reverse=True,
            )
            for i in range(cpu_nnodes):
                node = self.cpu_nodes[i]
                node_cpu = int(node['Resources']['CPU'])
                # How many CPU processes will actually be placed on this node
                # (last node may have fewer than ncpu_proc_per_node)
                procs_on_node = min(
                    ncpu_proc_per_node,
                    max(cpu_proc_count - i * ncpu_proc_per_node, 0),
                )
                # Use node_cpu//4 as the upper bound of "at most 1/4 CPU usage",
                # but don't request 160 CPU for just 1~2 processes.
                node_cap = _cpu_placement_group_cap(node_cpu)
                need = max(procs_on_node * cpu_pg_cpus_per_proc, 1)
                cpu_bundles.append({'CPU': min(node_cap, need)})

        self.cpu_node_map = {}
        for i in range(cpu_proc_count):
            node_idx = i // ncpu_proc_per_node
            # We don't strictly assert CPU per proc >= 1 here because for tail nodes with fewer processes,
            # the allocated CPU might be small (e.g. 1 process needs 1 CPU, but ncpu_proc_per_node=8).
            self.cpu_node_map[i] = (node_idx, 1)

        self.placement_groups = [ray.util.placement_group([bundle]) for bundle in bundles]
        self.cpu_placement_groups = [ray.util.placement_group([bundle]) for bundle in cpu_bundles]
        if self.placement_groups:
            ray.get([pg.ready() for pg in self.placement_groups])
        if self.cpu_placement_groups:
            ray.get([pg.ready() for pg in self.cpu_placement_groups])

        self.node_ranks = []
        if self.placement_groups:
            self.node_ranks = ray.get([
                ray.remote(Platform.get_node_rank).options(placement_group=pg).remote() for pg in self.placement_groups
            ])
        if self.node_ranks.count(0) > 1:
            self.node_ranks = list(range(len(self.placement_groups)))

        visible = []

        @ray.remote
        def get_visible_devices():
            return os.environ.get(Platform.get_platform(device_type).visible_device_env())

        if self.placement_groups:
            visible_device_futures = []
            for pg in self.placement_groups:
                probe_options = {'placement_group': pg}
                if device_type == 'GPU':
                    # Ask Ray for the GPUs owned by this placement group: a no-GPU probe only
                    # sees the node-global visible list and every group would select its first entry.
                    probe_options['num_gpus'] = nproc_per_node
                else:
                    probe_options['resources'] = {device_type: nproc_per_node}
                visible_device_futures.append(get_visible_devices.options(**probe_options).remote())
            visible = ray.get(visible_device_futures)

        self.visible_devices = []
        for visible_device in visible:
            if visible_device:
                visible_device = [int(device) for device in visible_device.split(',')]
            else:
                visible_device = list(range(nproc_per_node))
            self.visible_devices.append(visible_device)

        # The views the rest of infra reads: node -> placement group, physical rank -> placement, group -> replicas.
        self.node2pg: Dict[int, PlacementGroup] = {}
        # Map actual node indices to placement groups
        # For GPU/NPU groups, node indices start from self.min_node_idx
        if device_type != 'CPU':
            for i, placement_group in enumerate(self.placement_groups):
                actual_node_idx = self.min_node_idx + i
                self.node2pg[actual_node_idx] = placement_group
        else:
            # For CPU-only or when using default node_ranks
            for node_rank, placement_group in zip(self.node_ranks, self.placement_groups):
                self.node2pg[node_rank] = placement_group

        # Placement of every allocated physical rank, so a pool can grow onto ranks another group owns
        # (a sampler borrowing idle trainer devices).
        self.rank_placements = {}
        if device_type != 'CPU':
            # The device of every allocated physical rank; the views below all read this one table.
            rank_device = {
                rank: self.visible_devices[rank // nproc_per_node - self.min_node_idx][rank % nproc_per_node]
                for rank in all_ranks
            }
            for rank in all_ranks:
                self.rank_placements[rank] = {
                    'gpu_rank': rank_device[rank],
                    'placement_group': self.node2pg[rank // nproc_per_node],
                }

        self.device_groups = {}
        ray_address = str(ray.get_runtime_context().gcs_address)
        global_cpu_proc_idx = 0
        for group in groups:
            if (group.device_type or '').upper() != 'CPU':
                ranks = group.ranks
                gpus_per_worker = getattr(group, 'gpus_per_worker', 1)
                local_device_groups = []
                # Use original ranks for GPU mapping: ranks=[2,3] with nproc_per_node=4 must
                # map to gpu_rank [2,3], not [0,1].
                normalized_ranks = list(ranks)

                if gpus_per_worker > 1:
                    if len(normalized_ranks) % gpus_per_worker != 0:
                        raise ValueError(f"DeviceGroup '{group.name}': number of ranks ({len(normalized_ranks)}) "
                                         f'must be divisible by gpus_per_worker ({gpus_per_worker})')

                    num_workers = len(normalized_ranks) // gpus_per_worker
                    for worker_idx in range(num_workers):
                        start_idx = worker_idx * gpus_per_worker
                        worker_ranks = normalized_ranks[start_idx:start_idx + gpus_per_worker]
                        # All GPUs for a worker should be on the same node
                        node_ranks = [r // nproc_per_node for r in worker_ranks]
                        if len(set(node_ranks)) > 1:
                            raise ValueError(f"DeviceGroup '{group.name}': GPUs {worker_ranks} span multiple nodes. "
                                             f"Each worker's GPUs must be on the same node.")
                        local_device_groups.append(
                            dict(
                                gpu_rank=[rank_device[r] for r in worker_ranks],
                                placement_group=self.node2pg[node_ranks[0]],
                                ray_address=ray_address,
                                ranks=list(worker_ranks)))
                else:
                    for alloc_rank in normalized_ranks:
                        local_device_groups.append(
                            dict(
                                gpu_rank=[rank_device[alloc_rank]],
                                placement_group=self.node2pg[alloc_rank // nproc_per_node],
                                ray_address=ray_address,
                                ranks=[alloc_rank]))

                self.device_groups[group.name] = local_device_groups

                # Update the group's ranks to reflect actual worker count
                if gpus_per_worker > 1:
                    # Create virtual ranks for workers (not GPUs)
                    group.ranks = list(range(len(local_device_groups)))
            else:
                assert getattr(group, 'gpus_per_worker', 1) == 1
                ranks = group.ranks
                local_device_groups = []
                for _ in range(ranks):
                    local_device_groups.append(
                        dict(
                            placement_group=self.cpu_placement_groups[self.cpu_node_map[global_cpu_proc_idx][0]],
                            ray_address=ray_address))
                    global_cpu_proc_idx += 1
                self.device_groups[group.name] = local_device_groups

        self._set_views(groups, self.placement_groups, self.cpu_placement_groups, self.rank_placements,
                        self.device_groups)
        logger.info(f"nodes: {[n['NodeID'][:8] for n in self.nodes]}")
        logger.info(f'node_ranks: {self.node_ranks}')
        logger.info(f'node2pg keys: {list(self.node2pg.keys())}')

    def _set_views(self, group_configs: List[DeviceGroup], placement_groups: list, cpu_placement_groups: list,
                   rank_placements: Dict[int, dict], device_groups: Dict[str, List[dict]]) -> None:
        """The views every ``ResourceManager`` answers from; ``__init__`` and ``from_allocation`` both end here."""
        self.group_configs = group_configs
        self.placement_groups = placement_groups
        self.cpu_placement_groups = cpu_placement_groups
        self.rank_placements = rank_placements
        self.device_groups = device_groups
        self._publish_addresses()

    def _publish_addresses(self) -> None:
        """Attach actual node addresses to every reusable allocation, including physical rank views."""
        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        groups = list(dict.fromkeys(self.placement_groups + self.cpu_placement_groups))
        probe = ray.remote(_allocation_address)
        refs = [
            probe.options(num_cpus=0,
                          scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=group)).remote()
            for group in groups
        ]
        addresses = dict(zip(groups, ray.get(refs)))
        for placements in self.device_groups.values():
            for placement in placements:
                placement['node_ip'] = addresses[placement['placement_group']]
        for placement in self.rank_placements.values():
            placement['node_ip'] = addresses[placement['placement_group']]

    @staticmethod
    def noset_env():
        return {
            'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES': '1',
            'RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES': '1',
            'RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES': '1',
            'RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES': '1',
            'RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES': '1',
            'RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES': '1',
            'RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS': '1',
            'RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR': '1',
        }

    def get_config(self, group: str):
        for config in self.group_configs:
            if config.name == group:
                return config
        raise KeyError(f'No group {group} found in group list: {[group.name for group in self.group_configs]}')

    def get_group(self, group: str):
        if group not in self.device_groups:
            raise KeyError(f'No group {group} found in group list: '
                           f'{[group.name for group in self.group_configs]}')
        return self.device_groups[group]

    def destroy_placement_group(self):
        if getattr(self, '_external_allocation', False):
            return
        import ray
        for pg in self.placement_groups:
            ray.util.remove_placement_group(pg)
        for pg in self.cpu_placement_groups:
            ray.util.remove_placement_group(pg)

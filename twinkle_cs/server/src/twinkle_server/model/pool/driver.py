# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import re
import time
from twinkle_server.resources.runtime import RayRuntime
from twinkle_server.state.training_records import InstanceRecord, TrainingRuntimeContext
from twinkle_server.telemetry.metrics import MetricsRegistry

from twinkle.utils.logger import get_logger

logger = get_logger()


class RayInstanceDriver:

    def __init__(self, config, store, namespace, controller_name):
        self.config, self.store = config, store
        self.namespace, self.controller_name = namespace, controller_name
        self._metrics = MetricsRegistry.get()
        self.runtime = RayRuntime(
            namespace, allocation_timeout=config.allocation_timeout_s, shutdown_timeout=config.shutdown_timeout_s)

    def application_name(self, instance):
        return self.runtime.pool.name(instance.controller_epoch, instance.instance_id)

    async def allocate(self, instance, spec):
        started, status = time.monotonic(), 'error'
        tags = {'backend': spec.backend, 'mode': spec.mode, 'device_type': spec.device_type}
        try:
            allocation = await self.runtime.pool.allocate(
                spec.config.num_devices,
                spec.device_type,
                instance.controller_epoch,
                instance.instance_id,
                node_selector=spec.config.node_selector,
                num_nodes=spec.config.num_nodes,
            )
            status = 'success'
            return {
                'application_name': allocation.name,
                'placement_group_id': allocation.placement_group_id,
                'node_id': allocation.node_id,
                'node_name': allocation.node_name,
                'devices': list(allocation.devices),
                'nodes': allocation.nodes,
            }
        finally:
            self._metrics.training_allocation_seconds.record(
                time.monotonic() - started, attributes={
                    **tags, 'status': status
                })

    async def deploy(self, instance, spec):
        from ray.util.placement_group import get_placement_group
        from twinkle_server.model.app import build_model_app

        name = self.application_name(instance)
        context = TrainingRuntimeContext(
            instance_id=instance.instance_id,
            epoch=instance.controller_epoch,
            namespace=self.namespace,
            controller_name=self.controller_name,
            registry_name=name + '-registry',
        )
        kwargs = spec.config.model_dump(
            exclude={
                'num_devices',
                'num_nodes',
                'device_mesh',
                'min_replicas',
                'max_replicas',
                'idle_timeout_s',
                'adapter_config',
                'queue_config',
                'node_selector',
            },
            exclude_none=True,
        )
        if 'hybrid' in kwargs:
            kwargs['hybrid'] = spec.config.hybrid
        kwargs['train_mode'] = 'hybrid' if kwargs.get('hybrid') else spec.mode
        options = self.runtime.deployment_options(spec.deploy_options, name, spec.env_vars)
        actor_options = options['ray_actor_options']
        if (spec.backend == 'megatron' and kwargs['train_mode'] == 'lora' and instance.node_id
                and not options.get('placement_group_bundles') and not actor_options.get('fallback_strategy')):
            # The training PG pins the model ranks, but does not pin the Serve replica.
            # Keep the checkpoint publisher on the same node as the local snapshots.
            labels = dict(actor_options.get('label_selector') or {})
            labels.setdefault('ray.io/node-id', instance.node_id)
            actor_options['label_selector'] = labels
        app = build_model_app(
            model_id=spec.model_id,
            telemetry_base_model=instance.base_model,
            backend=spec.backend,
            nproc_per_node=spec.config.num_devices // spec.config.num_nodes,
            device_group={
                'name': 'model',
                'ranks': spec.config.num_devices,
                'device_type': spec.device_type
            },
            device_mesh={
                **spec.config.device_mesh.model_dump(exclude_none=True), 'device_type': spec.device_type
            },
            deploy_options=options,
            queue_config=spec.config.queue_config,
            data_plane_url=spec.data_plane_url,
            training_context=context,
            placement_group=await asyncio.to_thread(get_placement_group, name),
            allocation_devices=list(instance.devices),
            allocation_nodes=instance.nodes,
            allocation_node=instance.node_name,
            allocation_node_id=instance.node_id,
            **kwargs,
        )
        await self.runtime.deploy(
            instance.instance_id,
            name,
            app,
            f'/api/v1/training-runtime/{instance.instance_id}',
            lambda: self.shutdown(instance),
        )

    async def handle(self, instance):
        return await self.runtime.handle(instance.application_name or self.application_name(instance))

    async def create_training(self, instance, training, request):
        handle = await self.handle(instance)
        await handle.initialize_training.remote(training.model_dump(), request.model_dump())

    async def release_training(self, instance, training):
        handle = await self.handle(instance)
        await handle.release_training.remote(training.model_dump(), instance.resident and not instance.dirty)

    async def verify_operation(self, instance, request_id):
        handle = await self.handle(instance)
        return await handle.verify_operation.remote(request_id)

    async def shutdown(self, instance: InstanceRecord):
        name = instance.application_name or self.application_name(instance)
        try:
            spec = self.config.get(instance.base_model, instance.mode)
        except Exception:
            tags = {'backend': 'unknown', 'mode': instance.mode, 'device_type': 'unknown'}
        else:
            tags = {'backend': spec.backend, 'mode': spec.mode, 'device_type': spec.device_type}

        def observe_removal(duration, status):
            self._metrics.training_removal_seconds.record(duration, attributes={**tags, 'status': status})

        await self.runtime.shutdown(instance.instance_id, name, observe_removal=observe_removal)
        await self.store.models.unregister_replica_capacity(instance.instance_id)

    async def health(self, instance):
        async with asyncio.timeout(5):
            handle = await self.handle(instance)
            return await handle.runtime_identity.remote()

    async def recover_orphans(self):
        """Ownership names survive loss of the memory state actor."""
        pattern = re.compile(r'resources-' + re.escape(self.namespace)
                             + r'-(controller_[0-9a-f]{32})-(instance_[0-9a-f]{32})$')

        def decode(name):
            match = pattern.fullmatch(name)
            if match:
                return InstanceRecord(
                    controller_epoch=match[1],
                    instance_id=match[2],
                    application_name=name,
                    base_model='',
                    mode='full',
                    startup_deadline=0,
                )

        await self.runtime.recover_orphans(decode, self.shutdown)

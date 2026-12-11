# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
from fastapi import FastAPI, Request
from ray import serve
from twinkle_server.config.backend_dispatch import BackendSelector
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.deployment import LazyCleanupMixin, bind_deployment, build_deployment_app
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.middleware.auth import get_token_from_request
from twinkle_server.runtime import init_twinkle_runtime
from twinkle_server.state import ServerState, get_server_state
from twinkle_server.state.models import RuntimeContext
from twinkle_server.task_queue.mixin import TaskQueueMixin
from twinkle_server.utils import get_template_for_model, wrap_builder_with_device_group_env
from typing import Any

from twinkle import DeviceGroup
from twinkle.utils.logger import get_logger
from .concurrency import SamplerConcurrency
from .runtime import SamplerRuntime
from .tinker_handlers import _register_tinker_sampler_routes
from .twinkle_handlers import _register_twinkle_sampler_routes

logger = get_logger()


def _make_mock_sampler(kw: dict[str, Any]) -> Any:
    from .backends.mock_sampler import MockSampler

    return MockSampler(**kw)


def _make_vllm_sampler(kw: dict[str, Any]) -> Any:
    from twinkle.sampler import vLLMSampler

    return vLLMSampler(**kw)


def _make_vllm_async_sampler(kw: dict[str, Any]) -> Any:
    """Construct the vLLM backend with non-blocking generation admission."""
    from .backends.vllm_async import ServerVLLMSampler

    return ServerVLLMSampler(**kw)


def _make_sglang_sampler(kw: dict[str, Any]) -> Any:
    from twinkle.sampler import SGLangSampler

    return SGLangSampler(**kw)


def _make_sglang_async_sampler(kw: dict[str, Any]) -> Any:
    """Construct the sglang backend with non-blocking generation admission (for the data plane)."""
    from .backends.sglang_async import ServerSGLangSampler

    return ServerSGLangSampler(**kw)


def _make_torch_sampler(kw: dict[str, Any]) -> Any:
    """Construct the HF transformers engine sampler (the ``torch`` sampler_type)."""
    from twinkle.sampler import TransformersSampler

    return TransformersSampler(**kw)


# Single validate-then-dispatch selector for the sampler backend.
SAMPLER_SELECTOR = BackendSelector(
    'sampler_type',
    {
        'mock': _make_mock_sampler,
        'vllm': _make_vllm_sampler,
        'vllm_async': _make_vllm_async_sampler,
        'sglang': _make_sglang_sampler,
        'sglang_async': _make_sglang_async_sampler,
        'torch': _make_torch_sampler,
    },
)


def _construct_sampler_backend(
    sampler_type: str,
    sampler_kwargs: dict[str, Any],
    data_plane_url: str | None,
) -> Any:
    # Backend selection is explicit. DataPlane config controls where results
    # are stored, not which sampler implementation is instantiated.
    return SAMPLER_SELECTOR.construct(sampler_type, sampler_kwargs)


class SamplerManagement(LazyCleanupMixin, TaskQueueMixin):
    """Unified sampler management service: sampler lifecycle, Tinker /tinker/asample with
    rate limiting via TaskQueueMixin, concurrent Twinkle /twinkle/* inference, template
    configuration.

    ``__init__`` must stay synchronous: Ray Serve never awaits an async constructor. The
    async half (engine-actor readiness, template pinning) is completed from
    :meth:`check_health`; a failure there fails the deployment loudly.
    """

    @staticmethod
    def _model_has_experts(model_id: str) -> bool:
        """True when the checkpoint's config declares MoE experts (any family spelling).

        Reads only the config of the already-resolved local checkpoint; a resolution failure
        logs and answers False -- the engine load that follows surfaces the real error loudly.
        """
        try:
            from transformers import AutoConfig

            from twinkle.hub import HubOperation
            from twinkle.utils.unsafe import trust_remote_code
            path = HubOperation.download_model(model_id)
            config = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code())
            text_config = getattr(config, 'text_config', config)
            return any(
                getattr(text_config, key, None) for key in ('num_experts', 'n_routed_experts', 'num_local_experts',
                                                            'num_experts_per_tok', 'top_k_experts'))
        except Exception as exc:  # noqa: BLE001 - config probe must not mask the engine's own load error
            logger.warning('router-replay capture default skipped: cannot read experts config for %s (%s)', model_id,
                           exc)
            return False

    def __init__(self,
                 model_id: str,
                 nproc_per_node: int,
                 device_group: dict[str, Any],
                 device_mesh: dict[str, Any],
                 sampler_type: str,
                 engine_args: dict[str, Any] | None = None,
                 enable_router_replay: bool = False,
                 queue_config: TaskQueueConfig | None = None,
                 data_plane_url: str | None = None,
                 template: dict[str, Any] | None = None,
                 adapters: dict[str, Any] | None = None,
                 **kwargs):
        self.request_runtime = SamplerRuntime(self)
        self.device_group = DeviceGroup(**device_group)
        context = kwargs.pop('sampling_context', None)
        telemetry_base_model = kwargs.pop('telemetry_base_model', None) or model_id
        allocation_node = kwargs.pop('allocation_node', None)
        allocation_devices = ()
        if context is not None:
            context = RuntimeContext.model_validate(context)
            from twinkle.infra._ray.ray_helper import RayHelper
            from twinkle.infra._ray.resource_manager import ResourceManager
            allocation_devices = kwargs.pop('allocation_devices')
            RayHelper.resource_manager = ResourceManager.from_allocation(self.device_group,
                                                                         kwargs.pop('placement_group'),
                                                                         allocation_devices)
        self.device_mesh = init_twinkle_runtime(
            is_mock=(sampler_type == 'mock'),
            nproc_per_node=nproc_per_node,
            device_group=self.device_group,
            device_mesh_dict=device_mesh,
        )
        self.sampler_type = sampler_type
        self.model_id = model_id
        if enable_router_replay and sampler_type in ('vllm', 'vllm_async'):
            # R3 replays the routing the sampler reports, which the engine captures only on request;
            # an explicit engine_args value still wins so an operator can keep it off.
            # The capture default is MoE-only: vLLM's RoutedExpertsCapturer raises on a dense
            # checkpoint ("Cannot determine num_experts_per_tok: HF config has neither
            # 'num_experts_per_tok' nor 'top_k_experts'"), which killed every dense deploy replica.
            if self._model_has_experts(model_id):
                engine_args = dict(engine_args or {})
                engine_args.setdefault('enable_return_routed_experts', True)
        self.max_model_len = None
        if sampler_type in ('vllm', 'vllm_async'):
            limit = (engine_args or {}).get('max_model_len')
            if isinstance(limit, int) and limit > 0:
                self.max_model_len = limit
        # Deployed LoRA name->path mapping: /twinkle/sample* fall back to it when the request has
        # no adapter_uri (OpenAI-gateway shape: clients pass the adapter's public name as ``model``).
        self.deploy_adapters: dict[str, Any] = adapters or {}
        if context is not None:
            self.replica_id = context.instance_id
        else:
            self.replica_id = serve.get_replica_context().replica_id.unique_id

        sampler_kwargs: dict[str, Any] = {
            'model_id': model_id,
            'remote_group': self.device_group.name,
            'instance_id': self.replica_id,
        }
        if sampler_type != 'mock':
            sampler_kwargs.update(
                engine_args=engine_args or {},
                device_mesh=self.device_mesh,
                **{
                    k: v
                    for k, v in kwargs.items() if k not in ('engine_args', )
                },
            )
        else:
            sampler_kwargs.update(kwargs)
        self.sampler = _construct_sampler_backend(sampler_type, sampler_kwargs, data_plane_url)

        self.state: ServerState = get_server_state()
        from twinkle_server.data_plane import DataPlaneProxy
        self.data_plane = DataPlaneProxy(data_plane_url)

        actors = getattr(self.sampler, '_actors', None)
        self._init_task_queue(
            queue_config,
            deployment_name='Sampler',
            telemetry_base_model=telemetry_base_model,
            collect_width=len(actors) if actors else 1,
            compute_node=allocation_node,
            gpu_devices=allocation_devices if self.device_group.device_type == 'cuda' else (),
        )
        # ComputeWorker bounds the client future. Keep collecting the actual
        # backend result so a timed-out request cannot release live weights.
        self.sampler._ray_get_timeout = None
        self.sampling_guard = SamplerConcurrency()

        self._template_pinned = False
        # Async half's inputs (consumed by _complete_startup): engine readiness wait + template pin.
        self._startup_template = template
        self._startup_async_done = False

    async def _complete_startup(self) -> None:
        """The constructor's async half: engine readiness and template pinning, awaited once
        from the first :meth:`check_health`, after ``_init_task_queue`` installed the BackendGate
        that ``call_backend`` needs.
        """
        actors = getattr(self.sampler, '_actors', ())
        await asyncio.gather(*(actor.__ray_ready__.remote() for actor in actors))

        # Pin the configured chat template so the replica serves Trajectory inputs from its first
        # request; a pinned template also wins over any later /twinkle/set_template call.
        template = self._startup_template
        if template and hasattr(self.sampler, 'set_template'):
            template_kwargs = dict(template)
            template_cls = template_kwargs.pop('template_cls', None)
            if template_cls is None:
                raise ValueError("template must carry a 'template_cls' key naming the template class; got keys: "
                                 f'{sorted(template_kwargs) or "none"}')
            await self.call_backend(self.sampler.set_template, template_cls, **template_kwargs)
            self._template_pinned = True
        if self.sampler_type != 'mock' and not self._template_pinned:
            await self.call_backend(
                self.sampler.set_template, get_template_for_model(self.model_id), model_id=self.model_id)

    async def shutdown(self) -> None:
        self.sampling_guard.close()
        try:
            cancel_all = getattr(self.sampler, 'abort_all_inflight', None)
            if callable(cancel_all):
                await self.call_backend(cancel_all, admit=False)
        finally:
            try:
                await self.state.unregister_replica(self.replica_id)
            finally:
                await self.shutdown_task_queue()
                await self.sampling_guard.wait_closed()
                await self.request_runtime.shutdown()
                await self.data_plane.close()

    async def invoke(self, ticket, payload, stream_queue=None):
        return await self.request_runtime.invoke(ticket, payload, stream_queue)

    async def operation_done(self, ticket):
        return await self.request_runtime.operation_done(ticket)

    async def runtime_identity(self):
        return await self.request_runtime.runtime_identity()

    async def check_health(self) -> None:
        # First awaited instance method after the sync constructor: complete the async half once;
        # a failure here fails the deployment loudly.
        if not self._startup_async_done:
            self._startup_async_done = True
            await self._complete_startup()
        self.sampling_guard.check_available()

    async def _on_request_start(self, request: Request) -> str:
        request.state.base_model = self._telemetry_base_model
        await self.state.touch_replica_last_seen(self.replica_id)
        await self._ensure_state_cleanup_started()
        return get_token_from_request(request)


def build_sampler_app(model_id: str,
                      nproc_per_node: int,
                      device_group: dict[str, Any],
                      device_mesh: dict[str, Any],
                      deploy_options: dict[str, Any],
                      sampler_type: str,
                      engine_args: dict[str, Any] | None = None,
                      queue_config: TaskQueueConfig | None = None,
                      data_plane_url: str | None = None,
                      template: dict[str, Any] | None = None,
                      adapters: dict[str, Any] | None = None,
                      **kwargs):
    """Build a unified sampler application for text generation inference.

    Supports both Tinker (polling-style /tinker/asample) and
    Twinkle (synchronous /twinkle/*) sampler clients.

    Args:
        model_id: Model identifier (e.g., "Qwen/Qwen3.5-4B")
        nproc_per_node: Number of processes per node
        device_group: Device group configuration dict
        device_mesh: Device mesh configuration dict for parallelism
        deploy_options: Ray Serve deployment options
        sampler_type: Sampler selector — ``mock`` | ``vllm`` | ``vllm_async`` | ``sglang`` |
            ``sglang_async`` | ``torch``. Validated up front; bad values raise :class:`ConfigError`
            before any side effect. The ``*_async`` variants add the non-blocking submission interface
            (submit/pause/stop) that ``sample_to_data_plane`` requires; the plain ``vllm`` / ``sglang`` variants serve
            Trajectory / InputFeature sampling but cannot back the data plane.
        engine_args: Additional engine arguments for the sampler
        queue_config: Validated :class:`TaskQueueConfig` (rps_limit, tps_limit, etc.)
        template: a serializable chat-template spec (``{'template_cls': <name>, **kwargs}``) pinned on
            the sampler at construction. Forwarded to ``SamplerManagement`` below so the replica encodes
            Trajectory inputs from its first request and so ``/twinkle/set_template`` cannot clobber it.
        **kwargs: Additional arguments passed to the sampler

    Returns:
        Ray Serve deployment bound with configuration
    """
    # Fail fast at builder time on bad sampler_type values.
    sampler_type = SAMPLER_SELECTOR.validate(sampler_type)

    # Build the app via the shared scaffold, then bind the deployment; the Sampler passes its
    # FastAPI title/description/version through ``fastapi_kwargs``.
    managed = kwargs.get('sampling_context') is not None

    def register_routes(app: FastAPI, get_self: Any) -> None:
        if managed:

            def managed_self():
                # Internal compute URLs must not bypass the controller's tickets.
                raise RequestRejectedError('Sampling requests must use the stable sampler endpoint')

            dependency = managed_self
        else:
            dependency = get_self
        _register_tinker_sampler_routes(app, dependency)
        _register_twinkle_sampler_routes(app, dependency)

    app = build_deployment_app(
        'Sampler',
        register_routes,
        fastapi_kwargs={
            'title': 'Unified Sampler',
            'description': 'REST API for distributed text generation inference (Tinker + Twinkle)',
            'version': '1.0.0',
        },
        attach_replica_id_header=True,
        on_shutdown=lambda servable: servable.shutdown(),
    )
    # Same public-ingress credential as the pool router (else anonymous generation is accepted);
    # popped because SamplerManagement's constructor does not take it.
    from twinkle_server.middleware.auth import install_api_key_gate
    install_api_key_gate(app, kwargs.pop('api_key', None))

    # ``SamplerManagement.__init__`` takes ``enable_router_replay`` BETWEEN ``engine_args`` and
    # ``queue_config``. Binding positionally without it shifts ``queue_config`` / ``data_plane_url``
    # into the wrong slots, and the managed pool path (SamplerArgs.model_dump always carries
    # ``enable_router_replay``) then dies with "got multiple values for argument
    # 'enable_router_replay'". Pop it and bind it at its declared position.
    enable_router_replay = kwargs.pop('enable_router_replay', False)

    return bind_deployment(
        app,
        SamplerManagement,
        deploy_options,
        deployment_name='SamplerManagement',
        bind_args=(model_id, nproc_per_node, device_group, device_mesh, sampler_type, engine_args, enable_router_replay,
                   queue_config, data_plane_url),
        # ``template`` / ``adapters`` are named parameters, not in ``kwargs``; forward them
        # explicitly or the pinned-template / deployed-adapter branches never run.
        bind_kwargs={
            **kwargs, 'template': template,
            'adapters': adapters
        },
    )


build_sampler_app = wrap_builder_with_device_group_env(build_sampler_app)

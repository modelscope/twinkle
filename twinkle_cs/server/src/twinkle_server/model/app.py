# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Unified model management application.

Builds a single Ray Serve deployment (ModelManagement) that simultaneously handles
both Tinker (/tinker/*) and Twinkle (/twinkle/*) model endpoints.
"""
from __future__ import annotations

import asyncio
import importlib

from fastapi import FastAPI, Request
from typing import Any

from twinkle import DeviceGroup, remote_class
from twinkle.model.base import TrainableModel
from twinkle_server.config.backend_dispatch import BackendSelector
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.deployment import bind_deployment, build_deployment_app
from twinkle_server.runtime import init_twinkle_runtime
from twinkle_server.state import ServerState, get_server_state
from twinkle_server.state.training_records import TrainingRuntimeContext
from twinkle_server.task_queue import TaskQueueMixin
from twinkle_server.utils import wrap_builder_with_device_group_env
from twinkle.utils.logger import get_logger
from twinkle.utils.unsafe import trust_remote_code
from .runtime import TrainingRuntime
from .tinker_handlers import _register_model_tinker_routes
from .twinkle_handlers import _register_model_twinkle_routes

logger = get_logger()

__all__ = ['ModelManagement', 'build_model_app']

# Ctor kwargs consumed by the MultiLora wrappers' signatures but unknown to the
# plain model classes, where **kwargs flows into HF ``from_pretrained``. Dropped when the class
# being constructed is not a MultiLora wrapper.
_LORA_ONLY_CTOR_KWARGS = ('max_loras', 'max_r', 'max_length', 'target_modules', 'lora_config', 'max_num_labels')


def _strip_lora_only_ctor_kwargs(cls: type, kw: dict[str, Any]) -> None:
    """Drop the wrapper-only ctor kwargs when ``cls`` is not a MultiLora wrapper.

    The wrappers declare ``max_loras`` in their signature; a plain class does not, and its
    ``**kwargs`` would carry the keys into HF ``from_pretrained`` (``unexpected keyword argument
    'max_loras'``). Read the base class before the compat mixin is composed onto it.
    """
    import inspect

    if 'max_loras' in inspect.signature(cls.__init__).parameters:
        return
    for key in _LORA_ONLY_CTOR_KWARGS:
        kw.pop(key, None)


def _validate_model_task(kw: dict[str, Any]) -> None:
    """Resolve the declared ``task_type`` once, before choosing a backend.

    The readout family (seq_cls / reranker / value) is dual-path, like the model layer:
    a checkpoint that persists its own classification head (``*ForSequenceClassification``
    architectures) keeps the legacy path -- the head lives in the base and LoRA targets it
    (``score`` in ``target_modules``). Any other checkpoint gets the ATTACHED standard head
    instead: ``task=`` reaches the model constructor, which builds one head slot per LoRA
    slot (see ``MultiLoraTaskHeadSlots``). Either way ``task_type`` never leaks into the
    model's own construction kwargs.

    ``task_type`` is optional: it only sets the DEFAULT head task for a tenant that names
    none. The host itself pre-allocates the standard classification head for every slot and,
    where the deployment's model loader names an attachable family head, that family head too
    (see ``_resolve_decision_factory``), so one deployment serves tenants of different tasks.
    """
    task_type = kw.pop('task_type', None)
    if task_type is None:
        return
    if task_type == 'decision':
        loader = kw.get('model_loader')
        head_factory = getattr(loader, 'task_head_loader', None)
        if getattr(loader, 'task_type', None) != 'decision' or not callable(head_factory):
            raise ValueError('decision requires a family model_loader with task_head_loader()')
        kw['task'] = 'decision'
        kw['task_head_loader'] = head_factory()
        return
    from pathlib import Path
    from transformers import AutoConfig
    from twinkle.hub import HubOperation

    path = HubOperation.download_model(kw['model_id'])
    if task_type == 'embedding' and kw.get('model_cls') is None and (Path(path) / 'modules.json').is_file():
        raise ValueError(
            'native sentence-transformers checkpoint requires model_cls; '
            'the generic embedding wrapper cannot preserve its module pipeline')
    loader = kw.get('model_loader')
    config = (loader.process_config(loader.build_config(path)) if loader is not None else
              AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code()))
    architectures = getattr(config, 'architectures', None) or []
    classification = any(name.endswith('ForSequenceClassification') for name in architectures)
    num_labels = kw.get('num_labels')
    if task_type in ('seq_cls', 'reranker', 'value'):
        if classification:
            if num_labels is None or getattr(config, 'num_labels', None) != num_labels:
                raise ValueError('num_labels does not match the persisted classification head')
            from safetensors import safe_open
            head_found = False
            for file in Path(path).glob('model*.safetensors'):
                with safe_open(str(file), framework='pt', device='cpu') as weights:
                    for key in weights.keys():
                        if key.endswith(('score.weight', 'classifier.weight')):
                            if weights.get_slice(key).get_shape()[0] != num_labels:
                                raise ValueError('Persisted head weight shape does not match num_labels')
                            head_found = True
            if not head_found:
                raise ValueError('seq_cls requires persisted score/classifier weights in safetensors format')
        else:
            # Attached standard head: the model constructor validates num_labels / builds slots.
            kw['task'] = task_type
    elif classification:
        raise ValueError('causal_lm cannot use a classification checkpoint')


def _resolve_decision_factory(kw: dict[str, Any]) -> None:
    """Name the family head a multi-LoRA deployment pre-allocates, when the deployment did not.

    A deployment whose model loader is a decision family gets that family's head on every slot
    without having to declare ``task_type: decision``: the factory NAME is read off the loader
    here, the same way an explicit ``task_type=decision`` does. Families whose head is not an
    attachable module (they replace the forward instead) say so by raising NotImplementedError
    from ``task_head_loader``; they keep their native model path and get no decision leaf.
    """
    if kw.get('task_head_loader') is not None:
        return
    loader = kw.get('model_loader')
    head_factory = getattr(loader, 'task_head_loader', None)
    if getattr(loader, 'task_type', None) != 'decision' or not callable(head_factory):
        return
    try:
        kw['task_head_loader'] = head_factory()
    except NotImplementedError:
        logger.info(f'model_loader {type(loader).__name__} serves no attachable decision head; '
                    'the multi-LoRA host pre-allocates the standard classification head only.')


def _make_mock_model(kw: dict[str, Any]) -> Any:
    from .backends.mock_model import TwinkleCompatMockModel

    kw.pop('train_mode', None)  # mock backend behaves the same for lora/full
    return TwinkleCompatMockModel(**kw)


def _make_model_class(base: type) -> type:
    """Compose a model class with twinkle's tinker/twinkle compat mixin.

    This is the composition ``TwinkleCompatTransformersModel`` bakes in at import time, done at runtime
    for a class that arrives as an import spec. The result is decorated with ``remote_class`` for the
    same reason the built-in compat classes are: the outermost decorator layer is what names the class
    the workers hold, so a subclass that only inherits the (already wrapped) base ``__init__`` would
    spawn workers of the base class and lose every compat method.

    Args:
        base: The model class named by ``ModelArgs.model_cls``.
    """
    from .backends.transformers_model import _TransformersTinkerCompatMixin

    return remote_class()(type(f'TwinkleCompat{base.__name__}', (_TransformersTinkerCompatMixin, base), {}))


def _make_transformers_model(kw: dict[str, Any]) -> Any:
    train_mode = kw.pop('train_mode', 'lora')
    # Family-owned module paths keep all-linear LoRA on the language-model side
    # of a multimodal backbone, as on the loader's native training path.
    arch = getattr(kw.get('model_loader'), 'model_arch', None)
    if arch is not None:
        kw['model_arch'] = {name: getattr(arch, name) for name in
                            ('language_model', 'vision_tower', 'aligner', 'lm_head')
                            if getattr(arch, name, None)}
    # ``model_cls`` arrives as plain data and is resolved here, so the class object never reaches the
    # constructor -- it would either be rejected by the remote-class layer in safe mode
    # (``TWINKLE_TRUST_REMOTE_CODE=0``) or leak into every worker's constructor kwargs. The schema
    # allows it for non-hybrid transformers deployments.
    model_cls_spec = kw.pop('model_cls', None)
    if train_mode == 'full' and kw.get('language_model_only'):
        # The stripped tower is absent from the weights while hf_config still declares it, and a full
        # deployment's whole contract is "save a self-contained checkpoint" -- the model layer refuses
        # that save. Fail at deploy time instead of at the first checkpoint write, and before the
        # tenant-reload path tries to load the original tower back into a model that no longer has it.
        raise ValueError(
            'language_model_only requires a LoRA deployment: a full-parameter checkpoint would omit '
            'the removed vision tower and reload with a randomly initialized one. Set train_mode=lora '
            '(adapters carry no base weights), or drop language_model_only.'
        )
    if train_mode == 'full':
        from .backends.transformers_model import TwinkleCompatFullTransformersModel
        for key in _LORA_ONLY_CTOR_KWARGS:
            kw.pop(key, None)
        if kw.get('task') == 'decision' and getattr(kw.get('model_loader'), 'task_type', None) == 'decision':
            # The family loader attaches its single head while constructing the full model.
            kw.pop('task')
            kw.pop('task_head_loader', None)
        if kw.get('task') is None:
            kw.pop('num_labels', None)
        if model_cls_spec is not None:
            base = _resolve_model_cls(model_cls_spec)
            _strip_lora_only_ctor_kwargs(base, kw)
            return _make_model_class(base)(**kw)
        return TwinkleCompatFullTransformersModel(**kw)
    from .backends.transformers_model import (TwinkleCompatSpectralHybridTransformersModel,
                                              TwinkleCompatTransformersModel)

    if train_mode == 'hybrid':
        # The hybrid host subclasses the multi-LoRA one: same slot pool, same family-head leaf.
        _resolve_decision_factory(kw)
        return TwinkleCompatSpectralHybridTransformersModel(**kw)
    if model_cls_spec is not None:
        base = _resolve_model_cls(model_cls_spec)
        # LoRA mode reaches a plain class too: a deployment names one to serve a single adapter.
        _strip_lora_only_ctor_kwargs(base, kw)
        return _make_model_class(base)(**kw)
    _resolve_decision_factory(kw)
    return TwinkleCompatTransformersModel(**kw)


def _make_megatron_model(kw: dict[str, Any]) -> Any:
    train_mode = kw.pop('train_mode', 'lora')
    if train_mode == 'full':
        from .backends.megatron_model import TwinkleCompatFullMegatronModel
        for key in _LORA_ONLY_CTOR_KWARGS:
            kw.pop(key, None)
        return TwinkleCompatFullMegatronModel(**kw)
    from .backends.megatron_model import TwinkleCompatMegatronModel
    _resolve_decision_factory(kw)
    return TwinkleCompatMegatronModel(**kw)


def _require_trusted_imports(spec: str) -> None:
    """Gate a ``module:attr`` import spec behind the trust-remote-code switch.

    The specs are plain data crossing the Ray boundary, which is exactly what lets them slip past
    the remote-class layer's ``check_unsafe`` (that check sees only the constructor kwargs, not the
    import the replica performs later). Importing arbitrary code on request of a deployment config
    must stay behind the same switch the rest of remote-code execution honors, or safe mode
    (``TWINKLE_TRUST_REMOTE_CODE=0``) would promise more than it delivers.
    """
    if not trust_remote_code():
        raise ValueError(f'import spec {spec!r} requires TWINKLE_TRUST_REMOTE_CODE != 0')


def _resolve_model_loader(spec: str, model_id: str) -> Any:
    """Resolve a ``module:callable`` loader-factory spec and build the loader for ``model_id``.

    The deployment config names the factory as plain data (it crosses the Ray boundary), so it is
    imported generically here -- twinkle never imports a concrete model registry. swift points this at
    its own ``swift.dev.model.loader:build_model_loader``, which owns family resolution and returns a
    ``ModelLoaderProtocol`` object, or ``None`` to keep the generic AutoConfig/AutoModel path.
    """
    _require_trusted_imports(spec)
    module_name, _, attr = spec.partition(':')
    if not attr:
        raise ValueError(
            f'model_loader must be a "module:callable" import spec naming a loader factory, got {spec!r}')
    factory = getattr(importlib.import_module(module_name), attr)
    loader = factory(model_id)
    # Fail here, not at first use inside the model constructor: a misspelled factory that returns
    # something else would otherwise surface as an opaque AttributeError deep in the backend.
    if loader is not None and not callable(getattr(loader, 'build_config', None)):
        raise TypeError(f'model_loader factory {spec!r} returned {loader!r}, which is neither None nor a '
                        'ModelLoaderProtocol (missing callable build_config)')
    return loader


def _resolve_model_cls(spec: str) -> type:
    """Resolve a ``module:attr`` import spec into the model class it names.

    The sibling of ``_resolve_model_loader``: the class arrives as plain data (it crosses the Ray
    boundary), so it is imported generically here -- twinkle never imports a concrete model registry.
    swift points this at its own class, e.g.
    ``swift.dev.model.multi_lora_sentence_transformer_model:MultiLoraSentenceTransformerModel``.
    """
    _require_trusted_imports(spec)
    module_name, _, attr = spec.partition(':')
    if not attr:
        raise ValueError(f'model_cls must be a "module:attr" import spec naming a model class, got {spec!r}')
    obj = getattr(importlib.import_module(module_name), attr)
    if not (isinstance(obj, type) and issubclass(obj, TrainableModel)):
        raise TypeError(f'model_cls must name a TrainableModel subclass, got {spec!r} -> {obj!r}')
    return obj


# Single validate-then-dispatch selector for the model backend.
MODEL_SELECTOR = BackendSelector(
    'backend',
    {
        'mock': _make_mock_model,
        'transformers': _make_transformers_model,
        'megatron': _make_megatron_model,
    },
)


class ModelManagement(TrainingRuntime, TaskQueueMixin):
    """Unified model management service.

    Handles:
    - Base model and multiple LoRA adapters (multi-user)
    - Tinker training operations via /tinker/* endpoints (async/polling)
    - Twinkle training operations via /twinkle/* endpoints (synchronous)
    - Worker-local gradient state is keyed by the controller-issued training handle.
    - Per-user rate limiting via TaskQueueMixin

    ``__init__`` must stay synchronous: Ray Serve's FastAPI ingress wrapper calls the
    user constructor synchronously (ASGIIngressWrapper in ray/serve/api.py) -- an async
    ``__init__``'s coroutine is never awaited, so none of its body runs and the first
    request dies on a missing attribute. The startup body needs awaits throughout
    (runtime registration, model validation, worker readiness), so it lives in
    :meth:`_complete_startup`, completed once from :meth:`check_health` -- the first
    instance method Ray Serve awaits. Failing there still fails the deployment loudly,
    matching the old async-init semantics.
    """

    def __init__(self,
                 model_id: str,
                 nproc_per_node: int,
                 device_group: dict[str, Any],
                 device_mesh: dict[str, Any],
                 backend: str,
                 queue_config: TaskQueueConfig | None = None,
                 data_plane_url: str | None = None,
                 telemetry_base_model: str | None = None,
                 **kwargs):
        self._startup_args = (model_id, nproc_per_node, device_group, device_mesh, backend,
                              queue_config, data_plane_url)
        self._startup_kwargs = kwargs
        self._startup_async_done = False
        self._telemetry_base_model = telemetry_base_model or model_id

    async def _complete_startup(self) -> None:
        """The constructor's startup body (see the class docstring for why it lives here)."""
        model_id, nproc_per_node, device_group, device_mesh, backend, queue_config, data_plane_url = self._startup_args
        kwargs = self._startup_kwargs
        self.backend = backend
        self.device_group = DeviceGroup(**device_group)
        self.training_context = TrainingRuntimeContext.model_validate(kwargs.pop('training_context'))
        allocation_node = kwargs.pop('allocation_node', None)
        allocation_devices = kwargs.pop('allocation_devices')
        await self.initialize_training_runtime(self.training_context, kwargs.pop('placement_group'), allocation_devices)
        self.device_mesh = init_twinkle_runtime(
            is_mock=(backend == 'mock'),
            nproc_per_node=nproc_per_node,
            device_group=self.device_group,
            device_mesh_dict=device_mesh,
        )
        self.replica_id = self.training_context.instance_id
        self.max_loras = kwargs.get('max_loras', 5)
        self.base_model = model_id
        # ``train_mode`` selects LoRA multi-tenant (default) or exclusive
        # full-parameter training. Popped here so the underlying model
        # constructor never receives it; re-injected into ctor_kwargs so the
        # backend builder can pick the full vs LoRA wrapper class.
        self.train_mode = kwargs.pop('train_mode', 'lora')
        self._startup_template = kwargs.pop('template', None)
        # ``model_loader`` arrives as an import spec (plain data across the Ray boundary); resolve it to
        # the loader object here, in the replica, right before construction. ``None`` (unset, or no
        # family matched) leaves the generic AutoConfig/AutoModel path untouched.
        model_loader_spec = kwargs.pop('model_loader', None)

        ctor_kwargs: dict[str, Any] = {
            'model_id': model_id,
            'remote_group': self.device_group.name,
            'instance_id': self.replica_id,
            'train_mode': self.train_mode,
            **kwargs,
        }
        if model_loader_spec is not None:
            ctor_kwargs['model_loader'] = _resolve_model_loader(model_loader_spec, model_id)
        if self.device_mesh is not None:
            ctor_kwargs['device_mesh'] = self.device_mesh
        if backend != 'mock':
            await asyncio.to_thread(_validate_model_task, ctor_kwargs)
        self.model = MODEL_SELECTOR.construct(backend, ctor_kwargs)
        await self.wait_for_training_workers()

        self.state: ServerState = get_server_state()
        from twinkle_server.data_plane import DataPlaneProxy
        self.data_plane = DataPlaneProxy(data_plane_url)
        self._replica_registered = False
        self._model_unhealthy = False
        self._health_probe_task: asyncio.Task | None = None

        actors = getattr(self.model, '_actors', None)
        self._init_task_queue(
            queue_config,
            deployment_name='Model',
            enable_admission_gate=True,
            on_backend_timeout=self._probe_after_timeout,
            collect_width=len(actors) if actors else 1,
            telemetry_base_model=self._telemetry_base_model,
            compute_node=allocation_node,
            gpu_devices=allocation_devices if self.device_group.device_type == 'cuda' else (),
        )
        self.model._ray_get_timeout = self.task_queue_config.effective_execution_timeout
        self._training_states = {}
        await self._register_replica_on_startup()

    @property
    def data_world_size(self) -> int:
        """Effective data-parallel world size.

        Returns the real ``device_mesh.data_world_size`` for distributed
        backends; falls back to 1 on the ``mock`` backend where
        ``device_mesh`` is None.
        """
        return self.device_mesh.data_world_size if self.device_mesh is not None else 1

    async def _register_replica_on_startup(self) -> None:
        """Register this replica's capacity before Ray Serve marks it ready."""
        if not self._replica_registered:
            await self.state.register_replica(self.replica_id, 0 if self.is_full_mode else self.max_loras)
            await self.state.touch_replica_last_seen(self.replica_id)
            self._replica_registered = True

    async def check_health(self) -> None:
        # First awaited instance method after the synchronous constructor: complete the
        # startup body once. A failure here fails the deployment loudly, exactly like
        # the old async-init semantics.
        if not self._startup_async_done:
            self._startup_async_done = True
            await self._complete_startup()

    async def _on_request_start(self, request: Request) -> str:
        request.state.base_model = self._telemetry_base_model
        return await self.training_request_start(request)

    async def shutdown(self) -> None:
        """Explicit async cleanup — called via FastAPI shutdown event."""
        # Startup may have failed in _complete_startup before these existed;
        # guard so teardown does not mask the original startup error.
        if getattr(self, '_backend_gate', None) is not None:
            await self.shutdown_task_queue()
        if getattr(self, 'data_plane', None) is not None:
            await self.data_plane.close()

    async def _run_model_health_probe(self) -> dict:
        try:
            result = await self.call_backend(self.model.ping, admit=False)
            if result is True:
                return {'healthy': not self._model_unhealthy, 'detail': 'model actors alive'}
            self._model_unhealthy = True
            return {'healthy': False, 'detail': f'unexpected ping result: {result}'}
        except Exception as e:
            self._model_unhealthy = True
            return {'healthy': False, 'detail': f'model actor unreachable: {e}'}

    async def check_model_health(self) -> dict:
        """Run one coalesced actor probe outside the event loop."""
        current = getattr(self, '_health_probe_task', None)
        if current is None or current.done():
            self._health_probe_task = asyncio.create_task(self._run_model_health_probe())
        return await asyncio.shield(self._health_probe_task)

    def mark_unhealthy(self) -> None:
        """Flag this training runtime unhealthy until the controller replaces it."""
        self._model_unhealthy = True

    async def _probe_after_timeout(self) -> None:
        self._model_unhealthy = True

    @property
    def is_full_mode(self) -> bool:
        """True when this deployment runs exclusive full-parameter training."""
        return self.train_mode == 'full'

    def resolve_model_adapter_name(self, adapter_name: str | None) -> str | None:
        """Map a per-tenant adapter name to the name the model expects.

        In full-parameter mode every request targets the empty-string default
        optimizer group; in LoRA mode the per-tenant adapter name is used as-is.
        """
        if self.is_full_mode:
            return ''
        return adapter_name


def build_model_app(model_id: str,
                    nproc_per_node: int,
                    device_group: dict[str, Any],
                    device_mesh: dict[str, Any],
                    deploy_options: dict[str, Any],
                    backend: str,
                    queue_config: TaskQueueConfig | None = None,
                    data_plane_url: str | None = None,
                    **kwargs):
    """Build a unified model management application for distributed training.

    Supports both Tinker (polling-style) and Twinkle (synchronous) clients.

    Args:
        model_id: Base model identifier (e.g., "Qwen/Qwen3.5-4B")
        nproc_per_node: Number of processes per node for distributed training
        device_group: Device group configuration dict
        device_mesh: Device mesh configuration dict for tensor parallelism
        deploy_options: Ray Serve deployment options
        backend: Model backend selector — ``mock`` | ``transformers`` | ``megatron``.
            Validated up front; bad values raise :class:`ConfigError` before
            any side effect.
        queue_config: Task queue configuration (rate limiting, etc.)
        **kwargs: Additional model initialization arguments

    Returns:
        Configured Ray Serve deployment bound with parameters
    """
    # Fail fast on bad backend values at builder time (the launcher imports
    # this builder at startup, so the error surfaces before deployment).
    backend = MODEL_SELECTOR.validate(backend)

    # Build the FastAPI app + middleware stack + routes via the shared scaffold,
    # then bind the Ray Serve deployment. The Model passes its ``shutdown()``
    # teardown via ``on_shutdown``; the training controller owns handle routing.
    def register_routes(app: FastAPI, get_self: Any) -> None:
        _register_model_tinker_routes(app, get_self)
        _register_model_twinkle_routes(app, get_self)

    async def _on_shutdown(servable: Any) -> None:
        await servable.shutdown()

    app = build_deployment_app('Model', register_routes, on_shutdown=_on_shutdown, attach_replica_id_header=True)

    return bind_deployment(
        app,
        ModelManagement,
        deploy_options,
        deployment_name='ModelManagement',
        bind_args=(model_id, nproc_per_node, device_group, device_mesh, backend, queue_config, data_plane_url),
        bind_kwargs=kwargs,
    )


build_model_app = wrap_builder_with_device_group_env(build_model_app)

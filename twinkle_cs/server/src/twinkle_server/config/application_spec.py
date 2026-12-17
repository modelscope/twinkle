# Copyright (c) ModelScope Contributors. All rights reserved.
"""Per-deployment specs; args schemas use ``extra='forbid'`` so unknown keys fail at load time."""
from __future__ import annotations

import os
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Any, Literal

from .task_queue import TaskQueueConfig
from .training import ModelArgs

# ---------- shared helpers ------------------------------------------------- #


class _ArgsBase(BaseModel):
    """Base class for every per-deployment args schema (extra='forbid')."""

    model_config = ConfigDict(extra='forbid')


class HttpOptions(BaseModel):
    """HTTP listener settings (host/port, optional TLS).

    The ``ssl_*`` pair is forwarded verbatim to Ray Serve's ``HTTPOptions``;
    both must be set together for HTTPS, ``None`` keeps plain HTTP.
    """

    model_config = ConfigDict(extra='forbid')

    host: str = 'localhost'
    port: int = 8000
    ssl_keyfile: str | None = None
    ssl_certfile: str | None = None

    @model_validator(mode='after')
    def _ssl_pair_set_together(self) -> HttpOptions:
        if (self.ssl_keyfile is None) != (self.ssl_certfile is None):
            raise ValueError('ssl_keyfile and ssl_certfile must be set together to serve HTTPS')
        return self


# ---------- per-deployment args schemas ------------------------------------ #


class SamplerArgs(_ArgsBase):
    """Args for the ``sampler`` deployment.

    ``template`` (``{'template_cls': <name>, **kwargs}``) pins the chat template
    at replica startup via ``sampler.set_template``; a pinned template wins over
    any later ``/twinkle/set_template`` call. ``None`` keeps the gateway's
    name-based fallback (``get_template_for_model``).
    """

    model_id: str
    nproc_per_node: int = 1
    device_group: dict[str, Any]
    device_mesh: dict[str, Any]
    sampler_type: Literal['mock', 'vllm', 'vllm_async', 'sglang', 'sglang_async', 'torch']
    engine_args: dict[str, Any] | None = None
    #: Serve R3 router replay: the engine captures per-token MoE routing and a request that sets
    #: ``return_routed_experts`` receives it. Off by default: the routed-experts capturer is a
    #: MoE-only path -- on a dense model vLLM cannot determine ``num_experts_per_tok`` and dies
    #: at engine init. The RL recipe enables it explicitly (swift passes True whenever
    #: ``router_replay_mode != 'disabled'``); an explicit engine_args value still wins.
    enable_router_replay: bool = False
    #: Bearer credential for the sampler's own public routes; None leaves them
    #: unauthenticated. Set the SAME key as the gateway so direct calls cannot bypass its auth.
    api_key: str | None = None
    queue_config: TaskQueueConfig = Field(default_factory=TaskQueueConfig)
    node_selector: dict[str, str] = Field(default_factory=dict)
    data_plane_url: str | None = None
    template: dict[str, Any] | None = None
    #: Deployed LoRA adapters ``{public name: adapter path}`` (paths must be readable on the
    #: sampler worker node); a matching ``adapter_name`` resolves to that path. None = base model only.
    adapters: dict[str, str] | None = None
    min_replicas: int = Field(default=1, ge=0, strict=True)
    max_replicas: int = Field(default=1, gt=0, strict=True)
    idle_timeout_s: float = Field(default=600, gt=0, allow_inf_nan=False)
    target_ongoing_requests: int = Field(default=16, gt=0, strict=True)

    @model_validator(mode='after')
    def _validate_pool(self):
        if self.min_replicas > self.max_replicas:
            raise ValueError('sampler min_replicas must not exceed max_replicas')
        ranks = self.device_group.get('ranks', self.nproc_per_node)
        width = self.device_group.get('gpus_per_worker', 1)
        if type(ranks) is not int or ranks <= 0 or type(width) is not int or width <= 0 or ranks % width:
            raise ValueError('sampler device_group requires a positive device count divisible by gpus_per_worker')
        if self.sampler_type != 'mock':
            from twinkle.utils.device_mesh import DeviceMesh
            if DeviceMesh.from_sizes(**self.device_mesh).world_size != ranks:
                raise ValueError('sampler device_mesh world_size must equal its device count')
            tp = (self.engine_args or {}).get('tensor_parallel_size', width)
            if tp != width:
                raise ValueError('sampler tensor_parallel_size must equal gpus_per_worker')
        return self


class ServerStateArgs(_ArgsBase):
    """Typed args for the gateway's ``ServerState`` (YAML key ``server_config``).

    All fields default to ``None`` so unset values fall back to ``ServerState``'s
    own defaults; unknown keys fail validation (``extra='forbid'``).
    """

    expiration_timeout: float | None = None
    cleanup_interval: float | None = None
    per_token_model_limit: int | None = None
    metrics_update_interval: float | None = None
    actor_name: str | None = None

    def to_env_vars(self) -> dict[str, str]:
        """Serialize the four policy fields to env vars for Ray workers; unset
        fields are skipped and ``actor_name`` (a per-process cache key) is not emitted."""
        env: dict[str, str] = {}
        if self.expiration_timeout is not None:
            env['TWINKLE_SERVER_STATE_EXPIRATION_TIMEOUT'] = str(self.expiration_timeout)
        if self.cleanup_interval is not None:
            env['TWINKLE_SERVER_STATE_CLEANUP_INTERVAL'] = str(self.cleanup_interval)
        if self.per_token_model_limit is not None:
            env['TWINKLE_SERVER_STATE_PER_TOKEN_MODEL_LIMIT'] = str(self.per_token_model_limit)
        if self.metrics_update_interval is not None:
            env['TWINKLE_SERVER_STATE_METRICS_UPDATE_INTERVAL'] = str(self.metrics_update_interval)
        return env

    @classmethod
    def from_env(cls) -> ServerStateArgs | None:
        """Reconstruct policy fields from launcher-set env vars; ``None`` when no
        ``TWINKLE_SERVER_STATE_*`` key is set. ``actor_name`` stays ``None``."""
        exp = os.environ.get('TWINKLE_SERVER_STATE_EXPIRATION_TIMEOUT')
        clean = os.environ.get('TWINKLE_SERVER_STATE_CLEANUP_INTERVAL')
        limit = os.environ.get('TWINKLE_SERVER_STATE_PER_TOKEN_MODEL_LIMIT')
        interval = os.environ.get('TWINKLE_SERVER_STATE_METRICS_UPDATE_INTERVAL')
        if exp is None and clean is None and limit is None and interval is None:
            return None
        return cls(
            expiration_timeout=float(exp) if exp is not None else None,
            cleanup_interval=float(clean) if clean is not None else None,
            per_token_model_limit=int(limit) if limit is not None else None,
            metrics_update_interval=float(interval) if interval is not None else None,
        )


class ServerArgs(_ArgsBase):
    """Args for the gateway ``server`` deployment.

    ``api_key``, when set, requires ``Authorization: Bearer <key>`` on every
    route except liveness probes (/health, /ping, /twinkle/healthz*) and
    /models. ``owned_by`` is what the /models listing reports.
    """

    server_config: ServerStateArgs = Field(default_factory=ServerStateArgs)
    supported_models: list[Any] | None = None
    openai_model_aliases: dict[str, str] = Field(
        default_factory=dict, description='Explicit OpenAI request aliases for served base model names.')
    http_options: HttpOptions | None = None
    # twinkle_client appends '/api/v1' to base URLs, so default the gateway mount to
    # '/api/v1' here (keeps the ray-serve entry route aligned); an explicit route_prefix wins.
    route_prefix: str | None = '/api/v1'
    api_key: str | None = None
    owned_by: str = 'twinkle'


class ProcessorArgs(_ArgsBase):
    """Args for the ``processor`` deployment; deliberately no ``queue_config``
    field (``extra='forbid'`` rejects it in YAML)."""

    ncpu_proc_per_node: int | None = None
    device_group: dict[str, Any] | None = None
    device_mesh: dict[str, Any] | None = None


class DataPlaneArgs(_ArgsBase):
    """Args for the TransferQueue-backed client data plane."""

    config: dict[str, Any] | None = None


_ARGS_SCHEMA: dict[str, type[_ArgsBase]] = {
    'server': ServerArgs,
    'model': ModelArgs,
    'sampler': SamplerArgs,
    'processor': ProcessorArgs,
    'data_plane': DataPlaneArgs,
}

# ---------- ApplicationSpec ------------------------------------------------ #


def validate_processor_replicas(options: dict[str, Any]) -> None:
    """Ensure locally stored Processor objects always have one owning replica."""
    replicas = options.get('num_replicas')
    autoscaling = options.get('autoscaling_config')
    if replicas is not None and (type(replicas) is not int or replicas != 1):
        raise ValueError('Processor requires num_replicas: 1')
    if autoscaling is not None:
        if isinstance(autoscaling, BaseModel):
            autoscaling = autoscaling.model_dump()
        if (replicas is not None or not isinstance(autoscaling, dict) or autoscaling.get('min_replicas', 1) != 1
                or autoscaling.get('max_replicas', 1) != 1 or autoscaling.get('initial_replicas') not in (None, 1)):
            raise ValueError('Processor autoscaling_config must keep exactly one replica and omit num_replicas')


class ApplicationSpec(BaseModel):
    """One application entry under ``ServerConfig.applications``.

    ``args`` is validated against the schema selected by ``import_path``; a
    missing block is treated as ``{}``. Unknown keys are rejected.
    """

    model_config = ConfigDict(extra='forbid')

    name: str
    route_prefix: str = '/'
    import_path: Literal['server', 'model', 'sampler', 'processor', 'data_plane']
    # Required here, but the mode='before' validator below runs first and
    # always fills it (a missing block defaults to {}).
    args: ServerArgs | ModelArgs | SamplerArgs | ProcessorArgs | DataPlaneArgs
    deployments: list[dict[str, Any]] = Field(default_factory=list, max_length=1)

    @model_validator(mode='after')
    def _validate_processor_deployment(self) -> ApplicationSpec:
        if self.import_path == 'processor' and self.deployments:
            validate_processor_replicas(self.deployments[0])
        return self

    @model_validator(mode='before')
    @classmethod
    def _coerce_args_to_schema(cls, data: Any) -> Any:
        """Validate raw ``args`` against the schema for ``import_path``, avoiding
        ambiguous Pydantic Union resolution when schemas share field names."""
        if not isinstance(data, dict):
            return data
        import_path = data.get('import_path')
        if import_path not in _ARGS_SCHEMA:
            # Let Pydantic's Literal validator handle bad import_path values.
            return data
        schema = _ARGS_SCHEMA[import_path]
        raw_args = data.get('args')
        if isinstance(raw_args, schema):
            return data
        if raw_args is None:
            raw_args = {}
        # ``schema.model_validate`` rejects a non-dict itself with a clean
        # error, so no separate non-dict guard is needed here.
        return {**data, 'args': schema.model_validate(raw_args)}

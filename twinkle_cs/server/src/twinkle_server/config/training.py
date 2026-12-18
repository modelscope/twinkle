# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import math
from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, ValidationInfo, field_validator, model_validator
from twinkle_server.exceptions import RequestRejectedError
from typing import TYPE_CHECKING, Any, Literal

from twinkle.hub.model_alias import extract_model_alias
from .resource_options import ResourceOptions
from .task_queue import TaskQueueConfig

if TYPE_CHECKING:
    from .application_spec import ApplicationSpec


class SpectralHybridArgs(BaseModel):
    """Strict server-owned Spectral Hybrid allocation and optimizer defaults."""

    model_config = ConfigDict(extra='forbid')

    allocation_path: str = Field(min_length=1)
    default_lr_lora: float = Field(default=2.5e-5, gt=0)
    default_lr_fft: float = Field(default=1.0e-6, gt=0)

    @field_validator('default_lr_lora', 'default_lr_fft')
    @classmethod
    def _finite_learning_rate(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError('learning rate must be finite')
        return value


class AdapterConfig(BaseModel):
    """Session liveness and absolute lifetime of a training handle, in seconds."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    adapter_timeout: float | None = Field(default=1800, gt=0, allow_inf_nan=False)
    adapter_max_lifetime: float | None = Field(default=36000, gt=0, allow_inf_nan=False)


class TrainingArguments(BaseModel):
    """Training options shared by model YAML and resolved instance configuration."""

    model_config = ConfigDict(extra='forbid')

    min_replicas: int = Field(default=0, ge=0, strict=True)
    max_replicas: int | None = Field(default=None, gt=0, strict=True)
    idle_timeout_s: float = Field(default=1800, gt=0, allow_inf_nan=False)
    adapter_config: AdapterConfig = Field(default_factory=AdapterConfig)
    strategy: Literal['accelerate', 'native_fsdp'] | None = None
    queue_config: TaskQueueConfig = Field(default_factory=TaskQueueConfig)
    node_selector: dict[str, str] = Field(default_factory=dict)
    num_nodes: int = Field(default=1, gt=0, strict=True)
    max_length: int | None = Field(default=None, gt=0, strict=True)
    template: dict[str, Any] | None = None
    model_cls: str | None = None
    model_loader: str | None = None
    fsdp_config: dict[str, Any] | None = None
    memory_efficient_init: bool | None = Field(default=None, strict=True)
    gradient_checkpointing: bool | None = Field(default=None, strict=True)
    mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] | None = None
    # The readout family names the head task this deployment serves (see
    # ``twinkle/model/tasks.py``); ``causal_lm`` carries no head.
    task_type: Literal['causal_lm', 'embedding', 'seq_cls', 'reranker', 'value', 'decision'] | None = None
    num_labels: int | None = Field(default=None, gt=0, strict=True)
    language_model_only: bool | None = Field(default=None, strict=True)
    # Build the served model replay-enabled so it can replay sampler-exported
    # routed_experts; forwarded verbatim to the model ctor, and the sampler must export them.
    enable_router_replay: bool = Field(default=False, strict=True)
    # Attention backend / storage dtype forwarded to the transformers model ctor; a remote
    # packed/padding_free value readout requires flash_attention_2 (the processor guard refuses others).
    attn_implementation: str | None = None
    torch_dtype: str | None = None
    # Kernel op names installed on the served transformers model, forwarded to the ctor;
    # each op's availability check decides the platform (unsupported ops are a no-op).
    kernels: list[str] | None = None

    @field_validator('template')
    @classmethod
    def _validate_template(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            template_cls = value.get('template_cls')
            if not isinstance(template_cls, str) or not template_cls.strip():
                raise ValueError('template requires a nonempty template_cls')
        return value

    @model_validator(mode='after')
    def _validate_head(self):
        if self.task_type == 'seq_cls' and self.num_labels is None:
            raise ValueError('task_type="seq_cls" requires num_labels')
        if self.num_labels is not None and self.task_type not in ('seq_cls', 'reranker', 'value'):
            raise ValueError('num_labels requires a readout task_type (seq_cls / reranker / value)')
        if self.task_type == 'decision' and self.model_loader is None:
            raise ValueError('task_type="decision" requires a family model_loader')
        return self

    @model_validator(mode='after')
    def _validate_replicas(self):
        if self.max_replicas is not None and self.min_replicas > self.max_replicas:
            raise ValueError('min_replicas must not exceed max_replicas')
        return self

    def validate_backend(self, backend: str, *, mode: str, hybrid=None) -> None:
        if self.strategy is not None and backend != 'transformers':
            raise ValueError('strategy requires the transformers backend')
        if self.fsdp_config is not None and backend != 'transformers':
            raise ValueError('fsdp_config requires the transformers backend')
        if self.memory_efficient_init is not None and backend != 'transformers':
            raise ValueError('memory_efficient_init requires the transformers backend')
        if getattr(self, 'target_parameters', None) and (backend != 'transformers' or mode != 'lora' or hybrid):
            raise ValueError('target_parameters requires a transformers multi-LoRA deployment')
        if self.gradient_checkpointing is not None and backend != 'transformers':
            raise ValueError('gradient_checkpointing requires the transformers backend')
        if self.mixed_precision is not None and backend == 'mock':
            raise ValueError('mixed_precision requires the transformers or megatron backend')
        if hybrid is not None:
            if backend != 'transformers':
                raise ValueError('hybrid requires the transformers backend')
            if mode == 'full':
                raise ValueError('hybrid is not supported with train_mode="full"')
        if self.model_cls is not None and (backend != 'transformers' or mode not in ('lora', 'full')
                                           or hybrid is not None):
            raise ValueError('model_cls requires a transformers LoRA/full deployment')
        if self.model_loader is not None and backend == 'mock':
            raise ValueError('model_loader requires the transformers or megatron backend')
        if self.attn_implementation is not None and backend != 'transformers':
            raise ValueError('attn_implementation requires the transformers backend')
        if self.torch_dtype is not None and backend != 'transformers':
            raise ValueError('torch_dtype requires the transformers backend')
        if self.kernels is not None and backend != 'transformers':
            raise ValueError('kernels requires the transformers backend')


class LoraArguments(BaseModel):
    """LoRA parameters shared by YAML and LoRA instance configuration."""

    max_loras: int = Field(default=5, gt=0, strict=True)
    max_r: int = Field(default=32, gt=0, strict=True)
    target_modules: str | list[str] = 'all-linear'
    target_parameters: list[str] | None = None
    # Label capacity of the pre-allocated head on each multi-LoRA slot; tenants with more
    # labels are refused at bind time (raise the capacity and redeploy to serve them).
    max_num_labels: int = Field(default=100, gt=0, strict=True)
    hybrid: SpectralHybridArgs | None = None


class ModelArgs(TrainingArguments, LoraArguments):
    """Args for the ``model`` deployment; ``backend`` selects the model
    implementation (transformers / megatron / mock)."""

    model_id: str
    nproc_per_node: int = 1
    device_group: dict[str, Any]
    device_mesh: dict[str, Any]
    backend: Literal['mock', 'transformers', 'megatron']
    env_vars: dict[str, str] = Field(default_factory=dict)
    train_mode: Literal['lora', 'hybrid', 'full'] = 'lora'
    data_plane_url: str | None = None

    @model_validator(mode='after')
    def _validate_spectral_backend(self):
        self.validate_backend(self.backend, mode=self.train_mode, hybrid=self.hybrid)
        if self.language_model_only is not None and self.backend != 'megatron':
            raise ValueError('language_model_only requires the megatron backend')
        return self


class TrainingMesh(BaseModel):
    """Sizes accepted by DeviceMesh.from_sizes, including overlapping EP axes."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    device_type: str | None = None
    dp_size: int = Field(default=1, gt=0, strict=True)
    fsdp_size: int | None = Field(default=None, gt=0, strict=True)
    tp_size: int | None = Field(default=None, gt=0, strict=True)
    pp_size: int | None = Field(default=None, gt=0, strict=True)
    cp_size: int | None = Field(default=None, gt=0, strict=True)
    ep_size: int | None = Field(default=None, gt=0, strict=True)
    etp_size: int = Field(default=1, gt=0, strict=True)
    ep_fsdp_size: int | None = Field(default=None, gt=0, strict=True)
    vpp_size: int | None = Field(default=None, gt=0, strict=True)
    ulysses_size: int | None = Field(default=None, gt=0, strict=True)
    sequence_parallel: bool = False

    def world_size(self) -> int:
        from twinkle.utils.device_mesh import DeviceMesh

        return DeviceMesh.from_sizes(**self.model_dump(exclude_none=True)).world_size


class TrainingModeConfig(TrainingArguments):
    model_config = ConfigDict(extra='forbid', frozen=True)

    num_devices: int = Field(gt=0, strict=True)
    device_mesh: TrainingMesh

    @model_validator(mode='after')
    def _validate_resources(self):
        if self.num_devices % self.num_nodes:
            raise ValueError('num_devices must be divisible by num_nodes')
        if self.device_mesh.world_size() != self.num_devices:
            raise ValueError('device_mesh world_size must equal num_devices')
        return self


class LoraTrainingConfig(TrainingModeConfig, LoraArguments):
    pass


class TrainingModelConfig(BaseModel):
    """One application exposes one training mode and one instance specification."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    backend: Literal['mock', 'transformers', 'megatron']
    device_type: Literal['cuda', 'npu', 'mps', 'cpu']
    mode: Literal['lora', 'full']
    config: SerializeAsAny[TrainingModeConfig]
    route_prefix: str | None = None
    data_plane_url: str | None = None
    env_vars: dict[str, str] = Field(default_factory=dict)
    deploy_options: dict = Field(default_factory=dict)

    @field_validator('config', mode='before')
    @classmethod
    def _instance_config(cls, value, info: ValidationInfo):
        config_type = LoraTrainingConfig if info.data.get('mode') == 'lora' else TrainingModeConfig
        data = value.model_dump() if isinstance(value, TrainingModeConfig) else value
        return config_type.model_validate(data)

    @model_validator(mode='after')
    def _validate_backend(self):
        if (self.name.startswith('/') or any(part in ('', '.', '..') for part in self.name.split('/'))
                or any(char.isspace() or char in '?#%\\' for char in self.name)):
            raise ValueError('name must be a nonempty relative model path without dot segments')
        if self.device_type == 'cpu' and self.backend != 'mock':
            raise ValueError('cpu is supported only by the mock training backend')
        if self.backend == 'megatron' and self.config.num_devices < 2:
            raise ValueError('megatron training instances require at least 2 devices')
        if self.config.device_mesh.device_type not in (None, self.device_type):
            raise ValueError('device_mesh.device_type must match device_type')
        self.config.validate_backend(self.backend, mode=self.mode, hybrid=getattr(self.config, 'hybrid', None))
        return self

    @property
    def key(self) -> tuple[str, str]:
        return self.name, self.mode

    @property
    def capacity(self) -> int:
        return self.config.max_loras if isinstance(self.config, LoraTrainingConfig) else 1

    @classmethod
    def from_application(cls, app: ApplicationSpec) -> TrainingModelConfig:
        args = app.args
        if not isinstance(args, ModelArgs):
            raise TypeError('Training configuration requires model application arguments')
        if len(app.deployments) > 1:
            raise ValueError(f'{app.name}: a model application must have one deployment configuration')
        deployment = app.deployments[0] if app.deployments else {}
        device_type = str(
            args.device_group.get('device_type',
                                  args.device_mesh.get('device_type',
                                                       'cpu' if args.backend == 'mock' else 'cuda'))).lower()
        mode = 'full' if args.train_mode == 'full' else 'lora'
        fields = set(TrainingArguments.model_fields)
        if mode == 'lora':
            fields.update(LoraArguments.model_fields)
        config = {key: getattr(args, key) for key in fields}
        num_devices = args.device_group.get('ranks', args.num_nodes * args.nproc_per_node)
        if args.num_nodes > 1 and num_devices != args.num_nodes * args.nproc_per_node:
            raise ValueError('device_group.ranks must equal num_nodes * nproc_per_node for multi-node training')
        config.update(
            num_devices=num_devices,
            device_mesh={
                **args.device_mesh, 'device_type': device_type
            },
        )
        env_vars = {
            **(deployment.get('ray_actor_options') or {}).get('runtime_env', {}).get('env_vars', {}),
            **args.env_vars,
        }
        return cls(
            name=extract_model_alias(app.route_prefix) or app.name,
            model_id=args.model_id,
            backend=args.backend,
            device_type=device_type,
            mode=mode,
            config=config,
            route_prefix=app.route_prefix.rstrip('/') or '/',
            data_plane_url=args.data_plane_url,
            env_vars=env_vars,
            deploy_options={
                key: value
                for key, value in deployment.items() if key != 'name'
            },
        )


class TrainingConfig(ResourceOptions):
    """Resolved catalog; public model entries stay in applications."""

    models: tuple[TrainingModelConfig, ...] = ()

    @model_validator(mode='after')
    def _unique_names(self):
        names = [model.name for model in self.models]
        if len(names) != len(set(names)):
            raise ValueError('training model names must be unique')
        return self

    def get(self, name: str, mode: Literal['lora', 'full']) -> TrainingModelConfig:
        """Resolve a declared specification without allocating resources."""
        model = next((model for model in self.models if model.name == name), None)
        if model is None:
            raise RequestRejectedError(f'Unknown training model: {name}')
        if model.mode != mode:
            raise RequestRejectedError(f'Training model {name} does not provide {mode} mode')
        return model

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Request/response models for the twinkle-native model endpoints, shared by client and server.

Field roles: plain fields are control (never re-forwarded through ``**backend_kwargs``);
``backend_kwarg``/``backend_only`` fields forward when not None; ``passthrough`` dicts flatten
into backend kwargs. Requests are strict (unknown top-level fields fail 422); dynamic
parameters have a declared home in the passthrough regions.
"""
from __future__ import annotations

import hashlib
import json
from pydantic import UUID4, Field, JsonValue, StrictBool, StrictInt, field_validator, model_validator
from typing import Annotated, Any, Literal

from .base import ResponseModel, StrictRequest, backend_kwarg, backend_only, passthrough
from .component import DataRef
from .data import WireInputBatch


class CreateRequest(StrictRequest):
    """Body of ``POST /twinkle/create``: CPU-only capability handshake."""

    training_handles: bool = False


# --- Control-plane requests ---


class TrainingRequest(StrictRequest):
    """A training handle is control metadata, never a backend kwarg."""

    training_id: str = Field(min_length=1)
    adapter_name: str


_Temperature = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class TaskHeadTemperatureUpdate(StrictRequest):
    global_temperature: _Temperature | None = None
    kind_temperatures: list[_Temperature] = Field(min_length=1)


class TaskHeadTemperaturesRequest(TrainingRequest):
    """Read the bound head's temperatures, or replace them if update is supplied."""

    update: TaskHeadTemperatureUpdate | None = None


class TaskHeadTemperaturesResponse(ResponseModel):
    temperatures: TaskHeadTemperatureUpdate | None


class AdapterRequest(TrainingRequest):
    """The shared shape of an adapter-scoped operation.

    ``seq_id`` is an idempotency key (the submit shell claims ``(session, adapter, seq_id)``
    before enqueueing), not a backend parameter; it must stay declared or ``extra='forbid'``
    would reject it and silently disable dedup.
    """

    seq_id: int | None = None
    gradient_accumulation_steps: int | None = backend_kwarg(default=None, ge=1)


class StepRequest(AdapterRequest):
    """Body of ``POST /twinkle/step``."""

    optim_params: dict[str, JsonValue] | None = backend_kwarg(default=None)


class LrStepRequest(AdapterRequest):
    """Body of ``POST /twinkle/lr_step``."""

    # ``OptimizerParamScheduler.step(increment=...)``; the transformers scheduler has
    # no equivalent knob.
    increment: int | None = backend_only('megatron', default=None, ge=0)


class ClipGradNormRequest(AdapterRequest):
    """Body of ``POST /twinkle/clip_grad_norm``."""

    max_grad_norm: float = Field(default=1.0, gt=0)
    norm_type: int = Field(default=2, gt=0)


class ClipGradAndStepRequest(ClipGradNormRequest):
    """Body of ``POST /twinkle/clip_grad_and_step``."""

    optim_params: dict[str, JsonValue] | None = backend_kwarg(default=None)
    return_metrics: StrictBool | None = backend_kwarg(default=None)


class CalculateMetricRequest(TrainingRequest):
    """Body of ``POST /twinkle/calculate_metric``."""

    is_training: bool = True


# Inline forward family: one model per endpoint. Do NOT name the fwd-bwd model
# ``ForwardBackwardRequest`` -- tinker.types already exports that name.


class _ForwardBase(TrainingRequest):
    """Routing controls and dynamic loss parameters shared by inline and data-plane forwards."""

    router_replay_mode: Literal['disabled', 'R2', 'R3'] | None = backend_kwarg(default=None)
    router_replay_action: str | None = Field(default=None, description='Unsupported; use router_replay_mode')
    loss_kwargs: dict[str, JsonValue] = passthrough()

    @model_validator(mode='after')
    def validate_router_replay_parameters(self) -> _ForwardBase:
        if self.router_replay_action is not None:
            raise ValueError('router_replay_action is no longer supported; use router_replay_mode')
        misplaced = {'router_replay_mode', 'router_replay_action'}.intersection(self.loss_kwargs)
        if misplaced:
            raise ValueError(f'{", ".join(sorted(misplaced))} must not be passed in loss_kwargs; '
                             'use the top-level router_replay_mode field')
        return self


class _InlineForwardBase(_ForwardBase):
    """Fields common to the three inline forward endpoints."""

    inputs: WireInputBatch
    task: str | None = backend_kwarg(default=None)
    temperature: float | None = backend_kwarg(default=None, gt=0)
    return_logits: bool | None = backend_kwarg(default=None)
    micro_batch_size: int | None = backend_kwarg(default=None, ge=1)
    gradient_accumulation_steps: int | None = backend_kwarg(default=None, ge=1)
    # Read only by the transformers backend.
    sampling_masks: JsonValue | None = backend_only('transformers', default=None)


class ForwardRequest(_InlineForwardBase):
    """Body of ``POST /twinkle/forward``: keeps the graph, mutates no gradients."""

    disable_lora: bool | None = backend_kwarg(default=None)


class ForwardOnlyRequest(_InlineForwardBase):
    """Body of ``POST /twinkle/forward_only``: no graph, no gradients.

    ``adapter_name`` supplies the template and adapter context even with ``disable_lora``;
    no ``seq_id`` because nothing is mutated.
    """

    disable_lora: bool | None = backend_kwarg(default=None)
    continuation_token_ids: list[list[StrictInt]] | None = Field(
        default=None, description='One exact, already-generated reply per text trajectory to score')
    distillation_topk: StrictInt | None = backend_only(
        'transformers',
        default=None,
        ge=2,
        description='Return only the top token IDs and their logprobs normalized over those candidates')


class ForwardBackwardTaskRequest(_InlineForwardBase):
    """Body of ``POST /twinkle/forward_backward``: accumulates gradients."""

    seq_id: int | None = None
    sync_gradients: bool | None = backend_kwarg(default=None)
    loss_scale: float | None = backend_kwarg(default=None)
    return_outputs: bool | None = backend_kwarg(default=None)


# Data-plane forward family: ``input_refs``/``input_field``/``kwarg_fields`` are control fields;
# a DataRef is an opaque handle -- its rows never travel in this body.


class DataPlaneForwardRequest(_ForwardBase):
    """Body of the ``*_from_data_plane`` forward endpoints."""

    input_refs: list[DataRef] = Field(min_length=1)
    input_field: str | None = None
    # Values are *field paths*, not parameter values, so this is not a passthrough
    # region: nothing in it is forwarded verbatim.
    kwarg_fields: dict[str, str] = Field(default_factory=dict)
    seq_id: int | None = None
    task: str | None = backend_kwarg(default=None)
    temperature: float | None = backend_kwarg(default=None, gt=0)
    return_logits: bool | None = backend_kwarg(default=None)
    disable_lora: bool | None = backend_kwarg(default=None)
    micro_batch_size: int | None = backend_kwarg(default=None, ge=1)
    gradient_accumulation_steps: int | None = backend_kwarg(default=None, ge=1)


class DataPlaneForwardOnlyRequest(_ForwardBase):
    """Body of ``POST /twinkle/forward_only_from_data_plane``: read-only, so no ``seq_id``."""

    input_refs: list[DataRef] = Field(min_length=1)
    input_field: str | None = None
    kwarg_fields: dict[str, str] = Field(default_factory=dict)
    task: str | None = backend_kwarg(default=None)
    temperature: float | None = backend_kwarg(default=None, gt=0)
    return_logits: bool | None = backend_kwarg(default=None)
    disable_lora: bool | None = backend_kwarg(default=None)
    micro_batch_size: int | None = backend_kwarg(default=None, ge=1)
    gradient_accumulation_steps: int | None = backend_kwarg(default=None, ge=1)
    output_ref: DataRef | None = None
    output_fields: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def validate_output(self) -> DataPlaneForwardOnlyRequest:
        if (self.output_ref is None) != (len(self.output_fields) == 0):
            raise ValueError('output_ref and output_fields must be configured together')
        return self


# Plugin setters: plugin id as a control field plus one passthrough region for constructor args.
# No spelling check on passthrough keys: plugins may read args straight from **kwargs.


class SetLossRequest(TrainingRequest):
    loss_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()


class SetOptimizerRequest(TrainingRequest):
    optimizer_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()


class SetLrSchedulerRequest(TrainingRequest):
    scheduler_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()


class SetTemplateRequest(TrainingRequest):
    """Body of ``POST /twinkle/set_template``.

    No top-level ``model_id`` (the backend overrides it with its own ``tokenizer_id``);
    callers pass it through ``init_kwargs`` like any other template argument.
    """

    template_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()

    @field_validator('template_cls')
    @classmethod
    def registered_template_name(cls, value):
        if not value.isidentifier():
            raise ValueError('HTTP template setup requires a registered class name, not a source path')
        return value


class SetProcessorRequest(TrainingRequest):
    processor_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()


class AddMetricRequest(TrainingRequest):
    metric_cls: str
    is_training: bool | None = None
    init_kwargs: dict[str, JsonValue] = passthrough()


class ApplyPatchRequest(TrainingRequest):
    patch_cls: str
    init_kwargs: dict[str, JsonValue] = passthrough()


# --- Checkpoint I/O and adapter lifecycle ---


class SaveRequest(TrainingRequest):
    name: str | None = None
    client_save_id: UUID4 | None = None
    save_optimizer: bool = False
    is_sampler: bool = False
    consumed_train_samples: int | None = backend_kwarg(default=None, ge=0)
    merge_lora: bool | None = backend_only('megatron', default=None)

    def tracked_request_id(self) -> str | None:
        if self.client_save_id is None:
            return None
        payload = json.dumps(self.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
        return 'req_save_' + hashlib.sha256(payload.encode()).hexdigest()


class LoadRequest(TrainingRequest):
    name: str
    load_optimizer: bool = False
    no_load_optim: bool | None = backend_only('megatron', default=None)
    no_load_rng: bool | None = backend_only('megatron', default=None)
    strict: bool | None = backend_only('transformers', default=None)


class ResumeFromCheckpointRequest(TrainingRequest):
    """Body of ``POST /twinkle/resume_from_checkpoint``."""

    name: str
    adapter_name: str = ''
    resume_only_model: bool = False


class AddAdapterRequest(StrictRequest):
    client_create_id: str | None = None
    adapter_name: str
    # ``config`` is None for full-parameter training (no LoRA adapter) and a
    # serialized LoraConfig string for LoRA training.
    config: str | None = None
    save_dir: str | None = None
    gradient_accumulation_steps: int | None = backend_kwarg(default=None, ge=1)
    init_kwargs: dict[str, JsonValue] = passthrough()


class UploadToHubRequest(StrictRequest):
    """Body of ``POST /twinkle/upload_to_hub``; the server always uploads as a background task."""

    checkpoint_dir: str | dict[str, Any]
    hub_model_id: str
    hub_token: str | None = None
    client_upload_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator('checkpoint_dir', mode='before')
    @classmethod
    def extract_checkpoint_dir(cls, v):
        """Accept a ``save`` response dict and take its twinkle path; a missing key raises a
        validation error (422 naming the key), not a KeyError (500).
        """
        if isinstance(v, dict):
            if 'twinkle_path' not in v:
                raise ValueError("checkpoint_dir dict must contain 'twinkle_path'")
            return v['twinkle_path']
        return v


# --- Response models ---


class OkResponse(ResponseModel):
    """Response for endpoints whose underlying method returns None."""
    status: str = 'ok'


class ModelResult(ResponseModel):
    """Generic result wrapper."""
    result: Any


# --- Result-bearing responses ---


class ForwardResponse(ResponseModel):
    """Response for /forward and /forward_only endpoints (returns ModelOutput)."""
    result: Any


class ForwardBackwardResponse(ResponseModel):
    """Response for /forward_backward endpoint (returns ModelOutput)."""
    result: Any


class CalculateLossResponse(ResponseModel):
    """Response for /calculate_loss endpoint (returns float)."""
    result: float


class ClipGradNormResponse(ResponseModel):
    """Response for /clip_grad_norm endpoint (returns float as str)."""
    result: str


class GetTrainConfigsResponse(ResponseModel):
    """Response for /get_train_configs endpoint (returns str)."""
    result: str


class CalculateMetricResponse(ResponseModel):
    """Response for /calculate_metric endpoint (returns Dict)."""
    result: dict[str, Any]


class UploadToHubResponse(ResponseModel):
    repo_id: str
    revision: str


class SaveResponse(ResponseModel):
    """Response for /save endpoint (returns twinkle path + checkpoint dir)."""
    twinkle_path: str
    checkpoint_dir: str | None = None


class TrainingProgressResponse(ResponseModel):
    """Response for /resume_from_checkpoint endpoint."""
    result: dict[str, Any]


# --- Void responses (return None → OkResponse) ---

BackwardResponse = OkResponse
StepResponse = OkResponse
ZeroGradResponse = OkResponse
LrStepResponse = OkResponse
SetLossResponse = OkResponse
SetOptimizerResponse = OkResponse
SetLrSchedulerResponse = OkResponse
LoadResponse = OkResponse
SetTemplateResponse = OkResponse
SetProcessorResponse = OkResponse
ClipGradAndStepResponse = OkResponse  # With return_metrics=True, the task returns CalculateMetricResponse.
ApplyPatchResponse = OkResponse
AddMetricResponse = OkResponse

# --- Other responses ---


class TrainingHandleResponse(ResponseModel):
    training_id: str
    adapter_name: str


class CreateResponse(ResponseModel):
    """Response for /create endpoint."""
    status: str = 'ok'
    training_handles: bool = False
    tensor_wire_v1: bool = False

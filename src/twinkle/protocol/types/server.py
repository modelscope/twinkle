# Copyright (c) ModelScope Contributors. All rights reserved.
from pydantic import BaseModel, Field
from typing import List, Literal

from .base import ResponseModel, StrictRequest


class SupportedModel(BaseModel):
    """Information about a supported model (a nested value, so it keeps the plain base)."""
    model_name: str
    #: Non-None marks an adapter entry: requests route to ``base_model``'s sampler (the
    #: adapter path rides the sampler's ``adapters`` mapping, not the gateway).
    base_model: str | None = None


class ClientFeatures(ResponseModel):
    task_envelope: bool = True
    cancel: bool = False
    data_plane: bool = False
    full_training: bool = False
    batch_retrieve: bool = False


class ProtocolLimits(ResponseModel):
    long_poll_timeout_seconds: float | None = None
    max_payload_bytes: int | None = None
    max_batch_size: int | None = None


class GetServerCapabilitiesResponse(ResponseModel):
    """Versioned Twinkle-native capabilities with old-server defaults."""
    supported_models: List[SupportedModel]
    protocol_version: int = 1
    features: ClientFeatures = Field(default_factory=ClientFeatures)
    limits: ProtocolLimits = Field(default_factory=ProtocolLimits)


class HealthResponse(ResponseModel):
    status: str


class DeleteCheckpointResponse(ResponseModel):
    success: bool
    message: str


class WeightsInfoRequest(StrictRequest):
    twinkle_path: str


class CheckpointPathResponse(ResponseModel):
    """Response body for the /checkpoint_path endpoint."""
    path: str
    twinkle_path: str


class CapacityInfoResponse(ResponseModel):
    """Response body for the /capacity_info endpoint."""
    max_loras: int
    used_loras: int
    free_loras: int


class PoolLoraUsage(ResponseModel):
    """Point-in-time LoRA slot occupancy for one training pool."""
    base_model: str
    mode: Literal['lora', 'full']
    max_loras: int | None
    used_loras: int
    free_loras: int | None
    tenants: dict[str, int]


class LoraUsageResponse(ResponseModel):
    """Point-in-time LoRA occupancy across training pools, keyed by tenant fingerprint."""
    pools: list[PoolLoraUsage]

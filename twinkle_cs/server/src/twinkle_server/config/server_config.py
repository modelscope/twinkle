# Copyright (c) ModelScope Contributors. All rights reserved.
"""Aggregate-root server configuration.

``ServerConfig`` is the single Pydantic model that nests every configuration
subsystem the launcher consumes (telemetry, persistence, task-queue, and the
list of ``ApplicationSpec``). Loading a YAML file and validating it goes
through one entry point — ``ServerConfig.from_yaml(path)`` — so the launcher
no longer reaches into a raw dict.

Top-level fields use their current names with no aliases for legacy names
(``telemetry_config``, ``persistence_config``); the model is configured with
``extra='forbid'`` so a YAML that uses a legacy field is rejected with the
offending name pointed at.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from twinkle_server.exceptions import ConfigParseError
from .application_spec import ApplicationSpec, HttpOptions
from .persistence import PersistenceConfig
from .resource_options import ResourceOptions
from .task_queue import TaskQueueConfig
from .telemetry import TelemetryConfig
from .training import TrainingConfig, TrainingModelConfig


class ServerConfig(BaseModel):
    """Top-level server configuration aggregate root."""

    model_config = ConfigDict(extra='forbid')

    ray_namespace: str | None = None
    proxy_location: str | None = None
    trust_remote_code: bool | None = Field(
        default=None, description='Set TWINKLE_TRUST_REMOTE_CODE for the launcher and default Ray worker environment.')
    http_options: HttpOptions = Field(default_factory=HttpOptions)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    checkpoint_storage_limit_bytes: int | None = Field(
        default=None, gt=0, strict=True, description='Maximum bytes of persistent checkpoints per token.')
    task_queue: TaskQueueConfig = Field(default_factory=TaskQueueConfig)
    resources: ResourceOptions = Field(default_factory=ResourceOptions)
    applications: list[ApplicationSpec] = Field(default_factory=list)

    # ---- loading ---------------------------------------------------------- #

    @classmethod
    def from_yaml(cls, path: str | Path) -> ServerConfig:
        """Load and validate a YAML file into a ``ServerConfig``.

        Raises:
            FileNotFoundError: ``path`` does not exist or cannot be read.
            ConfigParseError: ``path`` exists but is not well-formed YAML.
            pydantic.ValidationError: a field or cross-field constraint
                fails — the error names every offending field.
        """
        from omegaconf import OmegaConf

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f'Config file not found: {p}')
        try:
            raw = OmegaConf.to_container(OmegaConf.load(p), resolve=True)
        except Exception as e:  # malformed YAML / OmegaConf parse failure
            raise ConfigParseError(f'Malformed YAML in {p}: {e}') from e
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigParseError(f'Top-level YAML in {p} must be a mapping, got {type(raw).__name__}', )
        if 'training_config' in raw:
            raise ConfigParseError(
                "top-level 'training_config' is a derived read-only view, not an input: declare model "
                "applications (import_path: 'model') under 'applications' instead — training_config "
                "is built from those entries at load time.")
        return cls.model_validate(raw)

    # ---- cross-field validation ------------------------------------------ #

    @model_validator(mode='after')
    def _validate_cross_field(self) -> ServerConfig:
        if sum(app.import_path == 'server' for app in self.applications) > 1:
            raise ValueError('configure one gateway per server')
        if self.persistence.mode == 'redis' and not self.persistence.redis_url:
            raise ValueError("persistence.redis_url is required when persistence.mode == 'redis'", )
        if self.training_config.models:
            static = [app for app in self.applications if app.import_path != 'model']
            names = {app.name for app in static}
            for model in self.training_config.models:
                if model.name in names:
                    raise ValueError(f'training model name conflicts with application: {model.name}')
                path = model.route_prefix
                if any(app.route_prefix.rstrip('/') == path for app in static):
                    raise ValueError(f'training route conflicts with application: {path}')
        return self

    @property
    def training_config(self) -> TrainingConfig:
        """Normalize model application args into the internal runtime catalog."""
        return TrainingConfig(
            **self.resources.model_dump(),
            models=[
                TrainingModelConfig.from_application(app) for app in self.applications if app.import_path == 'model'
            ])

    # ---- round-trip / serialization -------------------------------------- #

    def to_yaml_dict(self) -> dict[str, Any]:
        """Return a JSON-mode dict suitable for ``yaml.safe_dump`` / round-trip."""
        return self.model_dump(mode='json')

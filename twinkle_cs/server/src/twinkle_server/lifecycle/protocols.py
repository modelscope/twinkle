# Copyright (c) ModelScope Contributors. All rights reserved.
"""Host-contract protocols: queued deployments satisfy ``QueuedDeployment``, only ``ModelManagement`` is data-parallel,
and ``DataPlaneManagement`` satisfies neither.
"""
from __future__ import annotations

from fastapi import Request
from twinkle_server.config.task_queue import TaskQueueConfig
from twinkle_server.lifecycle.envelope import TaskEnvelope
from twinkle_server.state import ServerState
from typing import Any, Literal, Protocol, runtime_checkable

CheckpointKind = Literal['save', 'restore']


@runtime_checkable
class QueuedDeployment(Protocol):
    """A deployment that admits requests through the compute queue."""

    state: ServerState
    replica_id: str

    @property
    def task_queue_config(self) -> TaskQueueConfig:
        ...

    async def _on_request_start(self, request: Request) -> str:
        ...

    def assert_resource_exists(self, resource_id: str | None) -> None:
        ...

    async def _peek_terminal(self, request_id: str, *, fallback_status: str) -> TaskEnvelope:
        ...

    async def submit_and_peek(self, *args: Any, **kwargs: Any) -> TaskEnvelope:
        ...

    async def call_backend(self,
                           fn: Any,
                           /,
                           *args: Any,
                           admit: bool = True,
                           wait_on_cancel: bool = False,
                           **kwargs: Any) -> Any:
        ...


@runtime_checkable
class DataParallelDeployment(QueuedDeployment, Protocol):
    """A queued deployment that also shards a batch across data-parallel ranks."""

    @property
    def data_world_size(self) -> int:
        ...

# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Callable, Coroutine
from fastapi import Request
from twinkle_server.middleware.auth import get_session_id_from_request
from twinkle_server.validation import assert_request_supported
from typing import TYPE_CHECKING, Any

from twinkle.data_format import InputFeature, Trajectory, is_encoded
from twinkle.protocol.json_utils import json_safe
from twinkle.protocol.tensor_wire import decode_tensor, is_tensor_payload
from twinkle.protocol.types.base import FieldRole, fields_with_role
from twinkle.protocol.types.data import VLM_TENSOR_FIELDS, export_batch
from twinkle.protocol.types.lifecycle import TaskEnvelope
from twinkle.protocol.types.model import (AdapterRequest, DataPlaneForwardRequest, ForwardBackwardTaskRequest,
                                          SaveRequest, TrainingRequest)

if TYPE_CHECKING:
    from twinkle_server.lifecycle.protocols import CheckpointKind, DataParallelDeployment, QueuedDeployment

# Named seams shared by every queued twinkle-native handler.


def to_backend_inputs(inputs: Any, *, single: bool = False) -> Any:
    """Export wire-validated ``inputs`` as the objects the backend consumes (not a validation step).

    Exported with ``exclude_none`` semantics: unset optional fields stay absent
    (Twinkle_Core branches on key presence) and unknown keys are preserved. With
    ``single=True`` exactly one object is returned; any other batch size raises
    ``ValueError``.
    """
    entries = export_batch(inputs) if isinstance(inputs, list) else inputs
    if single:
        if isinstance(entries, list):
            if len(entries) != 1:
                raise ValueError('Streaming only supports a single input')
            entries = entries[0]
        if isinstance(entries, dict):
            return _as_backend_entry(entries)
        return entries
    if isinstance(entries, list):
        # A packed group (list[list[...]], see WireInputs) is exported member by member and
        # stays one item of the batch.
        return [[_as_backend_entry(member) if isinstance(member, dict) else member for member in entry] if isinstance(
            entry, list) else _as_backend_entry(entry) if isinstance(entry, dict) else entry for entry in entries]
    if isinstance(entries, dict):
        return [_as_backend_entry(entries)]
    return entries


def _as_backend_entry(entry: dict[str, Any]) -> Any:
    """One exported entry as its ``TypedDict`` shape."""
    if not is_encoded(entry):
        return Trajectory(**entry)
    result = InputFeature(**entry)
    media = VLM_TENSOR_FIELDS.intersection(result)
    first_image_value = result.get('images')
    while isinstance(first_image_value, list) and first_image_value:
        first_image_value = first_image_value[0]
    if isinstance(first_image_value, (float, int)):
        media = media | {'images'}
    if media:
        import torch
        for key in media:
            if key in VLM_TENSOR_FIELDS and is_tensor_payload(result[key]):
                result[key] = decode_tensor(result[key])
            elif result[key] is not None and not isinstance(result[key], torch.Tensor):
                result[key] = torch.as_tensor(result[key])
    return result


def backend_kwargs(body: Any) -> dict[str, Any]:
    """Keyword arguments forwarded to the backend call: non-``None`` ``BackendKwarg``
    fields plus flattened ``Passthrough`` contents. Control fields are never forwarded.
    """
    model_cls = type(body)
    kwargs: dict[str, Any] = {}
    for name in fields_with_role(model_cls, FieldRole.BackendKwarg):
        value = getattr(body, name)
        if value is not None:
            kwargs[name] = value
    for name in fields_with_role(model_cls, FieldRole.Passthrough):
        region = getattr(body, name) or {}
        overlap = set(region) & set(kwargs)
        if overlap:
            raise ValueError(f'{name} collides with declared backend parameters: {", ".join(sorted(overlap))}')
        kwargs.update(region)
    return kwargs


def checked_template_kwargs(cls_name: Any, kwargs: dict, *, processor: bool = False, sampler: bool = False) -> dict:
    """Default-deny at every HTTP / startup template boundary, for every sampler and backend type.

    The class must already be registered in the worker's template (or processor) namespace: a dotted
    import path -- which the backend would otherwise import and execute -- is never accepted. Only
    the boundary's argument keys survive, and ``trust_remote_code`` can never exceed server policy.
    """
    from twinkle_server.exceptions import RequestRejectedError

    import twinkle.processor as processor_namespace
    import twinkle.template as template_namespace
    from twinkle.utils.unsafe import trust_remote_code
    namespace = processor_namespace if processor else template_namespace
    kind = 'processor' if processor else 'template'
    if not isinstance(cls_name, str) or not hasattr(namespace, cls_name):
        raise RequestRejectedError(f'{cls_name!r} is not a registered {kind} class on this worker')
    if sampler:
        allowed = {
            'template_spec', 'model_id', 'trust_remote_code', 'padding_free', 'padding_side', 'cp_partition_mode'
        }
    elif processor:
        allowed = {'template_spec', 'padding_free', 'padding_side', 'cp_partition_mode'}
    else:
        allowed = {'template_spec'}
    extra = set(kwargs) - allowed
    if extra:
        raise RequestRejectedError(f'unsupported {kind} arguments: {sorted(extra)}')
    if kwargs.get('trust_remote_code'):
        kwargs = {**kwargs, 'trust_remote_code': trust_remote_code()}
    return kwargs


def input_metrics(self: DataParallelDeployment, body: Any, *, data_parallel: bool = False) -> dict[str, Any]:
    """Scheduling metrics (input_tokens, and batch_size/data_world_size) from validated wire models."""
    inputs = body.inputs
    # A packed batch is a list of groups; its tokens are the members'.
    leaves = [leaf for entry in inputs for leaf in (entry if isinstance(entry, list) else [entry])]
    lengths = [len(getattr(entry, 'input_ids', None) or ()) for entry in leaves]
    input_tokens = sum(lengths)
    metrics: dict[str, Any] = {'input_tokens': input_tokens, 'max_seq_tokens': max(lengths, default=0)}
    if data_parallel:
        metrics['batch_size'] = len(inputs)
        metrics['data_world_size'] = self.data_world_size
    return metrics


def resolve_twinkle_adapter_name(request: Request, adapter_name: str | None) -> str | None:
    """Build an adapter name scoped to the session or client."""
    if adapter_name is None or adapter_name == '':
        return None
    owner_id = get_session_id_from_request(request) or request.state.client_id
    return owner_id + '-' + adapter_name


async def run_submit(
    self: QueuedDeployment,
    request: Request,
    body: TrainingRequest,
    *,
    task_type: str,
    backend_call: Callable[..., Coroutine],
    metrics: Callable[[Any, Any], dict[str, Any]] | None = None,
    assert_resource: bool = True,
    capability: str | None = None,
    checkpoint_kind: CheckpointKind | None = None,
) -> TaskEnvelope:
    """Common submit sequence shared by every queued twinkle-native handler.

    Order is load-bearing: request start -> adapter resolution -> preflight ->
    ``submit_and_peek``; every admission check runs before any state write. Deployment
    compatibility is checked here, before enqueue, so a rejected request runs on zero
    data-parallel ranks; passthrough keys are forwarded unjudged. Keep this a plain
    helper, not a signature-rewriting decorator: handlers must keep natural FastAPI
    signatures so Ray Serve can cloudpickle the app.

    ``backend_call(self, body, adapter_name, token)`` must return a JSON-safe task
    result. ``metrics(self, body)`` supplies scheduling kwargs (omit for control-plane
    ops); ``assert_resource=False`` for endpoints that create/drop the adapter;
    ``capability`` names the backend capability the endpoint needs.
    """
    token = await self._on_request_start(request)
    adapter_name = body.training_id
    request.state.training_id = adapter_name

    # ---- Preflight: decidable from the body plus this deployment's backend, so it
    # runs before any state write and before the enqueue. ----
    assert_request_supported(self, body, capability=capability)

    schedule_kwargs = metrics(self, body) if metrics is not None else {}
    if checkpoint_kind is not None:
        schedule_kwargs['checkpoint_kind'] = checkpoint_kind

    async def _task():
        if assert_resource:
            self.assert_resource_exists(adapter_name)
        # backend_call must yield a JSON-safe result: it is serialized into a TaskEnvelope
        # over HTTP, where a raw torch.Tensor fails pydantic. json_safe is idempotent.
        return json_safe(await backend_call(self, body, adapter_name, token))

    # Idempotent dedup: claim (session, adapter, seq_id) -> request_id atomically before enqueue.
    # The adapter must be in the key: per-model seq counters start at 1 within a process-global session.
    if isinstance(body, SaveRequest) and (request_id := body.tracked_request_id()) is not None:
        return await submit_tracked_save(self, _task, body.training_id, request_id, token, task_type, **schedule_kwargs)
    sequenced = isinstance(body, (AdapterRequest, ForwardBackwardTaskRequest, DataPlaneForwardRequest))
    return await submit_training_task(
        self,
        _task,
        training_id=body.training_id,
        stream=f'native::{get_session_id_from_request(request)}::{task_type}',
        seq_id=body.seq_id if sequenced else None,
        peek=True,
        token=token,
        task_type=task_type,
        **schedule_kwargs)


async def submit_tracked_save(self, factory, training_id, request_id, token, task_type, **kwargs):

    async def submit():
        # Save receipts are independent opaque IDs. They have no ordering or high-water mark.
        key = f'tracked-save::{request_id}'
        prior = await self.state.claim_seq(key, request_id, math.ceil(self.sequence_retention_s))
        if prior is not None:
            return await self._peek_terminal(prior, fallback_status='pending')
        try:
            return await self.submit_and_peek(
                factory, model_id=training_id, token=token, task_type=task_type, request_id=request_id, **kwargs)
        except Exception:
            if await self.state.get_future(request_id) is None:
                await self.state.release_seq(key)
            raise

    submission = asyncio.create_task(submit())
    try:
        return await asyncio.shield(submission)
    except asyncio.CancelledError:
        self._queue_tasks.add(submission)
        submission.add_done_callback(self._queue_task_done)
        raise


async def submit_training_task(self,
                               factory,
                               *,
                               training_id: str,
                               stream: str,
                               seq_id: int | None,
                               peek: bool = False,
                               **kwargs):
    """Submit with explicit request identity; retain claims once any future was written."""
    request_id = kwargs.pop('request_id', None) or f'req_{uuid.uuid4().hex}'
    if seq_id is not None:
        prior = await self.state.claim_training_seq(training_id, stream, seq_id, request_id, self.sequence_retention_s)
        if prior is not None:
            if peek:
                return await self._peek_terminal(prior, fallback_status='pending')
            return {'request_id': prior, 'model_id': training_id}
    submit = self.submit_and_peek if peek else self.schedule_task
    try:
        return await submit(factory, model_id=training_id, request_id=request_id, **kwargs)
    except Exception:
        # A failed response after enqueue must not allow the same update to run twice.
        if seq_id is not None and await self.state.get_future(request_id) is None:
            await self.state.release_training_seq(training_id, stream, seq_id, request_id)
        raise

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Submit_Endpoint shell and the named seams every queued handler shares.

The Inline_Fast_Path wait itself (``submit_and_peek``) lives on
:class:`~twinkle_server.task_queue.mixin.TaskQueueMixin`, since it operates on
queue state; this module owns the request-shaped pieces around it.
"""
from __future__ import annotations
import asyncio
import math
import uuid
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from fastapi import Request

from twinkle.data_format import InputFeature, Trajectory, is_encoded
from twinkle.protocol.json_utils import json_safe
from twinkle.protocol.types.base import FieldRole, fields_with_role
from twinkle.protocol.types.data import VLM_TENSOR_FIELDS, export_batch
from twinkle.protocol.types.lifecycle import TaskEnvelope
from twinkle.protocol.types.model import (
    AdapterRequest,
    DataPlaneForwardRequest,
    ForwardBackwardTaskRequest,
    SaveRequest,
    TrainingRequest,
)
from twinkle_server.middleware.auth import get_session_id_from_request
from twinkle_server.validation import assert_request_supported

if TYPE_CHECKING:
    from twinkle_server.lifecycle.protocols import CheckpointKind, DataParallelDeployment, QueuedDeployment

# --------------------------------------------------------------------------- #
# Named seams shared by every queued twinkle-native handler.
# --------------------------------------------------------------------------- #


def to_backend_inputs(inputs: Any, *, single: bool = False) -> Any:
    """Seam A: export wire-validated ``inputs`` as the objects the backend consumes.

    This is an *export*, not a validation step. The request model declares ``inputs``
    as :data:`~twinkle.protocol.types.data.WireInputBatch`, so a malformed batch is
    already rejected during FastAPI body parsing -- before a future record exists and
    before anything reaches a GPU. Validating here instead would put the first check
    inside the queued task, where a rejection has already cost an enqueue.

    Entries arrive as wire models and are exported with ``exclude_none`` semantics, so
    unset optional fields stay absent (Twinkle_Core branches on key presence) and
    unknown keys the caller sent are preserved. ``InputFeature`` / ``Trajectory`` are
    ``TypedDict``s, so constructing them is a plain dict build.

    With ``single=True`` exactly one object is returned (the streaming path accepts
    only one input) and a batch of any other size is a ``ValueError``. Plain dicts pass
    through with their encoded media tensors restored: JSON lists cannot be passed to
    a template's tensor collator, nor concatenated row-wise without losing shape.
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
        return [
            [_as_backend_entry(member) if isinstance(member, dict) else member for member in entry]
            if isinstance(entry, list) else _as_backend_entry(entry) if isinstance(entry, dict) else entry
            for entry in entries
        ]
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
            if result[key] is not None and not isinstance(result[key], torch.Tensor):
                result[key] = torch.as_tensor(result[key])
    return result


def backend_kwargs(body: Any) -> dict[str, Any]:
    """Seam B: the keyword arguments forwarded to the backend call.

    Exactly two sources, both declared on the request model (see
    :mod:`twinkle.protocol.types.base`):

    1. fields whose role is ``BackendKwarg``, included iff their value is not ``None``;
    2. the contents of every ``Passthrough`` field, flattened.

    Control fields are never forwarded. That exclusion is the point of the field roles:
    forwarding *all* declared non-``None`` fields would re-send ``inputs`` /
    ``adapter_name`` / ``seq_id``, which the handlers already pass explicitly -- a
    duplicate keyword argument at best, and a protocol field leaking into a backend
    signature at worst.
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


def input_metrics(self: DataParallelDeployment, body: Any, *, data_parallel: bool = False) -> dict[str, Any]:
    """Seam C: scheduling metrics (input_tokens, and batch_size/data_world_size).

    Reads validated wire models, so no isinstance guards: ``inputs`` is a list and
    ``input_ids`` is either absent or a list of ints.
    """
    inputs = body.inputs
    # A packed batch is a list of groups; its tokens are the members'.
    leaves = [leaf for entry in inputs for leaf in (entry if isinstance(entry, list) else [entry])]
    input_tokens = sum(len(getattr(entry, 'input_ids', None) or ()) for entry in leaves)
    metrics: dict[str, Any] = {'input_tokens': input_tokens}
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
    """The common Submit_Endpoint judgment sequence, called by every queued
    twinkle-native handler instead of being repeated in each.

    Order is load-bearing: request start -> adapter resolution -> preflight ->
    ``submit_and_peek`` (whose ``schedule_task`` runs its own resource preflight).
    Every admission check runs before any state write, so a rejected request writes
    nothing.

    ``assert_request_supported`` is the one place the request is checked against *this
    deployment*: a parameter that only exists on the other backend and an endpoint this
    backend does not implement are decided here -- before the seq claim and before the
    enqueue, so a rejected request runs on zero data-parallel ranks. Putting these checks
    in the queued task instead would let an incompatible request cost a full GPU dispatch.
    Passthrough keys are forwarded unjudged (no spelling check): see
    :mod:`twinkle_server.validation.backend_compat`.

    A plain helper, not a signature-rewriting decorator: each handler keeps its natural
    FastAPI signature so the app stays shallow enough for Ray Serve to cloudpickle (a
    signature-patching wrapper once deepened the route graph past CPython's C-stack
    recursion guard during ``serve.ingress``).

    Upload uses the background I/O path; sampling uses concurrent admission.
    Their scheduling entrypoints apply the same preflight and Future ownership rules.
    Training creation/release belongs to the public Router and Controller, rather
    than this compute-operation shell.

    ``backend_call(self, body, adapter_name, token)`` runs the endpoint-specific call
    and returns the JSON-safe task result. ``metrics(self, body)`` supplies scheduling
    kwargs; omit it for control-plane ops. ``assert_resource`` guards on the adapter
    existing before the work runs; set it False for endpoints that create/drop it.
    ``capability`` names the backend capability the endpoint needs, when the endpoint is
    not implemented by every backend.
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
        # Enforce the contract above that backend_call yields a JSON-safe result: the
        # value is stored verbatim as the future result and later serialized into a
        # TaskEnvelope over HTTP, where a raw torch.Tensor (the split-path forward /
        # calculate_loss outputs) fails pydantic. json_safe is idempotent, so handlers
        # that already convert (data-plane, sampler) pass through unchanged.
        return json_safe(await backend_call(self, body, adapter_name, token))

    # ---- Idempotent dedup: a client-supplied seq_id makes a retried stateful op
    # apply at most once. Claim (session_id, adapter, seq_id) -> request_id atomically
    # before enqueue; a hit returns the original task's envelope instead of re-enqueuing.
    # Only grad-mutating client calls set seq_id, so other endpoints skip this.
    #
    # The adapter must be part of the key. Each client model object owns its own seq
    # counter starting at 1, while session_id is process-global -- so two adapters
    # trained from one process would collide on (session, seq) and the second
    # forward_backward would be dropped as a duplicate AND handed the first adapter's
    # loss. That is a silent wrong-result bug, i.e. the exact failure this dedup
    # exists to prevent, one level up. ----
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

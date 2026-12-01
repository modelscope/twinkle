# Copyright (c) ModelScope Contributors. All rights reserved.
"""Twinkle-native routes for the Sampler deployment.

Registered by ``_register_twinkle_sampler_routes(app, self_fn)`` -- module-level route
registration closing over ``self_fn`` via ``Depends``, not a mixin: there is no
inheritance relationship with the deployment class. Provides /twinkle/* sampler
endpoints.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, List, Optional

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import StreamingResponse

if TYPE_CHECKING:
    from .app import SamplerManagement

import numpy as np

import twinkle.protocol.types as types
from twinkle.data_format import PoolingParams, SamplingParams, last_assistant_text
from twinkle.protocol.headers import H_SAMPLE_IDEMPOTENCY_KEY, H_SAMPLE_IDEMPOTENCY_SUPPORTED
from twinkle.data_format.sampling import sampled_token_logprobs
from twinkle.protocol.json_utils import json_safe, wire_trajectory
from twinkle.protocol.serialize import deserialize_object
from twinkle.protocol.types import sampler as sampler_types
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.exceptions import EndpointUnavailableError, RequestRejectedError, ResourceNotFoundError
from twinkle_server.lifecycle.submit import backend_kwargs, resolve_twinkle_adapter_name, to_backend_inputs
from twinkle_server.sampler.submission import existing_sample, sample_submission
from twinkle_server.sampler.weights import is_full_checkpoint, resolve_sampler_weights, sample_with_weights
from twinkle_server.task_errors import task_error_payload
from twinkle_server.telemetry.correlation import MODEL_ID
from twinkle_server.telemetry.tracing import traced_operation
from .runtime import request_execution_scope

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


def _deployed_adapter_uri(service: SamplerManagement, adapter_name: str, required: bool | None) -> str | None:
    uri = service.deploy_adapters.get(adapter_name) if adapter_name else None
    if required and not uri:
        raise ResourceNotFoundError(f"Adapter '{adapter_name}' is not deployed on this sampler.")
    if uri and (os.path.isabs(uri) or os.path.isdir(uri)) and is_full_checkpoint(uri):
        raise RequestRejectedError(f"Adapter '{adapter_name}' must point to a LoRA checkpoint.")
    return uri


#: Sentinel for a value that cannot cross the HTTP boundary and must be omitted from its container.
_DROP = object()
_JSON_PRIMITIVES = (str, int, float, bool, type(None))


def _json_safe_value(value):
    """Recursively convert one InputFeature value into JSON-safe form.

    numpy arrays and torch tensors become nested lists and mappings/sequences are walked, so a media
    field nested inside ``messages`` is reached too. Anything else that JSON cannot represent -- above
    all the raw ``PIL.Image`` objects a multimodal encode leaves in ``messages``/``images`` -- is
    dropped (``_DROP``): the token-level features (``input_ids``/``labels``/``completion_mask``/...) are
    what a token-in-token-out caller re-feeds, and the client already holds the media it sent, so the
    un-serializable pixels add nothing to the response and would otherwise fail ``dump_json``.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            safe = _json_safe_value(item)
            if safe is not _DROP:
                out[key] = safe
        return out
    if isinstance(value, (list, tuple)):
        return [safe for safe in (_json_safe_value(item) for item in value) if safe is not _DROP]
    if isinstance(value, _JSON_PRIMITIVES):
        return value
    tolist = getattr(value, 'tolist', None)
    if callable(tolist):
        try:
            return value.tolist()
        except Exception:
            pass
    return _DROP


def _serialize_input_feature(feature: dict) -> dict:
    """A returned trajectory without the media and ``user_data`` the request already carries: the
    client restores them from its own copy, so the heavy payload never travels back."""
    return _json_safe_value(
        json_safe({key: value for key, value in feature.items() if key not in ('images', 'videos', 'audios', 'user_data')})
    )


def _build_rollout_rows_and_tags(
    sample_models: list,
    *,
    group_ids: list[str] | None,
    policy_version: int | None,
    adapter_uri: str | None,
) -> tuple[list[dict], list[dict]]:
    """Flatten sampler output to one TQ row per generated sequence."""
    resolved_group_ids = group_ids or [uuid.uuid4().hex for _ in sample_models]
    if len(resolved_group_ids) != len(sample_models):
        raise ValueError(f'group_ids contains {len(resolved_group_ids)} values for '
                         f'{len(sample_models)} sampler inputs')
    rows = []
    tags = []
    for prompt_index, (response, group_id) in enumerate(zip(sample_models, resolved_group_ids)):
        for generation_idx, sequence in enumerate(response.sequences):
            sampled_logprobs = sampled_token_logprobs(sequence.tokens, sequence.logprobs)
            rows.append({
                'train_input': sequence.new_input_feature,
                'sampled_logprobs': sampled_logprobs,
                'tokens': sequence.tokens,
                'decoded': sequence.decoded,
                'stop_reason': sequence.stop_reason,
                'routed_experts': json_safe(sequence.routed_experts),
                'sampling_masks': json_safe(sequence.sampling_masks),
                'prompt_logprobs': response.prompt_logprobs,
                'topk_prompt_logprobs': response.topk_prompt_logprobs,
            })
            tags.append({
                'record_type': 'sample',
                'group_id': group_id,
                'prompt_index': prompt_index,
                'generation_idx': generation_idx,
                'rollout_status': 'ROLLOUT_DONE',
                'rollout_policy_version': policy_version,
                'rollout_adapter_uri': adapter_uri,
            })
    return rows, tags


def _to_sample_response_models(
    responses, *, prompt_token_ids_echoed: bool = False
) -> List[types.SampleResponseModel]:
    """Convert internal sampler responses to the HTTP response schema."""
    sample_models = []
    for response in responses:
        sequences = [
            types.SampledSequenceModel(
                stop_reason=sequence.stop_reason,
                tokens=list(sequence.tokens),
                logprobs=list(sequence.logprobs) if sequence.logprobs is not None else None,
                decoded=sequence.decoded,
                text=last_assistant_text(sequence.new_input_feature)
                if sequence.new_input_feature is not None
                else None,
                new_input_feature=(
                    _serialize_input_feature(sequence.new_input_feature)
                    if sequence.new_input_feature is not None
                    else None
                ),
                routed_experts=json_safe(sequence.routed_experts),
                sampling_masks=({'token_ids': json_safe(sequence.sampling_masks.token_ids),
                                 'offsets': json_safe(sequence.sampling_masks.offsets)}
                                if sequence.sampling_masks is not None else None),
            ) for sequence in response.sequences
        ]
        sample_models.append(
            types.SampleResponseModel(
                sequences=sequences,
                # The prompt's own ids, which is what makes a reply served over
                # HTTP trainable: paired with a sequence's tokens they are the
                # exact ids the model ran on, so a caller never has to re-encode
                # the text and hope the tokenizer agrees with itself.
                prompt_token_ids=(list(response.prompt_token_ids) if response.prompt_token_ids is not None else None),
                prompt_token_ids_echoed=prompt_token_ids_echoed,
                prompt_logprobs=response.prompt_logprobs,
                topk_prompt_logprobs=response.topk_prompt_logprobs,
            ))
    return sample_models


async def _stream_queue(q, sentinel, request_id: str, total_timeout: float, single_get_timeout: float = 60.0):
    loop = asyncio.get_running_loop()
    start = loop.time()
    try:
        while True:
            remaining = total_timeout - (loop.time() - start)
            if remaining <= 0:
                payload = task_error_payload(
                    'sample_stream exceeded the execution time bound', request_id=request_id, error_code=504)
                yield json.dumps(payload) + '\n'
                break
            try:
                item = await asyncio.wait_for(
                    loop.run_in_executor(None, q.get), timeout=min(single_get_timeout, remaining))
            except asyncio.TimeoutError:
                payload = task_error_payload(
                    'sample_stream timed out waiting for the next token', request_id=request_id, error_code=504)
                yield json.dumps(payload) + '\n'
                break
            if item == sentinel:
                break
            if isinstance(item, Exception):
                payload = task_error_payload(f'{type(item).__name__}: {item}', request_id=request_id, error_code=500)
                yield json.dumps(payload) + '\n'
                break
            delta, reason = item
            yield json.dumps({'delta': delta, 'finish_reason': reason}) + '\n'
    finally:
        try:
            q.shutdown(force=True)
        except Exception:
            pass


async def _await_futures(service: SamplerManagement, futures: List[Any], request_ids: List[str]):
    """Collect submit futures off the event loop (``result()`` blocks); the first failure is raised.

    Each future is the sampler's submit return: waiting on it is a LOCAL operation on the handle --
    no per-status RPC round trip. On failure the group's result is discarded, so its siblings are
    aborted instead of running to an end nobody reads; each stop is isolated so one failure cannot
    block the rest, and the original exception is what propagates.
    """
    loop = asyncio.get_running_loop()
    waiters = [loop.run_in_executor(None, future.result) for future in futures]
    results_task = asyncio.gather(*waiters)
    try:
        results = await asyncio.shield(results_task)
        return [response for result in results for response in result]
    except BaseException:
        await _abort_group(service, waiters, request_ids)
        if results_task.done() and not results_task.cancelled():
            results_task.exception()
        raise


async def _abort_group(service, waiters, request_ids):
    """Keep the sampling guard until accepted submissions settle or the backend is invalidated."""
    async def settle():
        try:
            async with asyncio.timeout(service.task_queue_config.effective_execution_timeout):
                try:
                    await service.call_backend(service.sampler.abort_requests, request_ids)
                except Exception as error:
                    logger.warning('Failed to abort sibling generations %s', request_ids, exc_info=True)
                    service.sampling_guard.invalidate_weights(error)
                await asyncio.shield(asyncio.gather(*waiters, return_exceptions=True))
        except BaseException as error:
            service.sampling_guard.invalidate_weights(error)
            logger.warning('Sibling generations did not settle: %s', request_ids, exc_info=True)

    await _finish_cleanup(asyncio.create_task(settle()))


async def _finish_cleanup(task):
    """Defer repeated caller cancellation until the cleanup task has terminated."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


def _submit_group(service: SamplerManagement, inputs: List[Any], params: Any, *,
                  adapter_name: str, adapter_path: Optional[str],
                  futures: Optional[List[Any]] = None,
                  request_ids: Optional[List[str]] = None) -> tuple[List[Any], List[str]]:
    """Submit one generation per input; returns (futures, request_ids) in input order.

    Synchronous on purpose: the caller wraps it in ``call_backend`` (the backend gate's executor),
    which is also what hands each future back across the event-loop boundary. Each trajectory gets
    a request_id here, which the engine uses as its request id; the ids come back alongside the
    futures so a failed group can abort its siblings by the same ids.
    """
    futures = [] if futures is None else futures
    request_ids = [] if request_ids is None else request_ids
    for entry in inputs:
        trajectory = dict(entry)
        trajectory.setdefault('request_id', uuid.uuid4().hex)
        request_ids.append(trajectory['request_id'])
        futures.append(service.sampler.submit(trajectory, params, adapter_name=adapter_name,
                                              adapter_path=adapter_path))
    return futures, request_ids


def _register_twinkle_sampler_routes(app: FastAPI, self_fn: Callable[[], SamplerManagement]) -> None:
    """Register all /twinkle/* sampler routes on the given FastAPI app.

    self_fn is a zero-argument callable returning the current SamplerManagement replica instance.
    It is wired in via Depends so it is resolved lazily at request time.
    """

    @app.post('/twinkle/create', response_model=sampler_types.SamplerCreateResponse)
    async def create(
        response: Response, self: SamplerManagement = Depends(self_fn)) -> sampler_types.SamplerCreateResponse:
        """Health check / session creation endpoint."""
        response.headers[H_SAMPLE_IDEMPOTENCY_SUPPORTED] = '1'
        return sampler_types.SamplerCreateResponse()

    @app.post('/twinkle/sample', response_model=types.TaskEnvelope)
    async def sample(request: Request, body: types.SampleRequest,
                     self: SamplerManagement = Depends(self_fn)) -> types.TaskEnvelope:
        """Sample completions from the model.

        Supports Trajectory or InputFeature inputs, with optional LoRA adapter.
        """
        token = await self._on_request_start(request)
        request_id = body.tracked_request_id(token)
        submission = None
        if H_SAMPLE_IDEMPOTENCY_KEY in request.headers:
            if request_id is not None:
                raise RequestRejectedError('Use either client_sample_id or the sample idempotency header.')
            submission = sample_submission(request, 'twinkle/sample', self._telemetry_base_model, await request.json())
        if submission and await existing_sample(self.state, submission, token) is not None:
            return await self._peek_terminal(submission.request_id, fallback_status='pending')

        training_id = None
        deployed_uri = None
        if body.adapter_uri:
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            training_id = await asyncio.to_thread(checkpoint_manager.sampling_training_id, body.adapter_uri)
        else:
            deployed_uri = _deployed_adapter_uri(self, body.adapter_name, body.require_deployed_adapter)

        async def _task():
            resolved_uri = deployed_uri
            if body.adapter_uri:
                _, resolved_uri = checkpoint_manager.parse_adapter_uri(body.adapter_uri)
            adapter_name = resolve_twinkle_adapter_name(request, body.adapter_name) or ''

            # Parse inputs (shared seam; batch form)
            inputs = to_backend_inputs(body.inputs)

            # Build sampling params
            params = None
            if body.sampling_params:
                params = SamplingParams.from_dict(body.sampling_params)

            # token_only leaves feature assembly to the client for both text and media prompts.
            extra = {'token_only': True} if body.token_only else {}

            async def generate(adapter_path):
                return await self.call_backend(
                    self.sampler.sample,
                    inputs,
                    params,
                    adapter_name=adapter_name,
                    adapter_path=adapter_path,
                    wait_on_cancel=request_id is not None,
                    **extra,
                )

            responses = await sample_with_weights(
                self, resolved_uri, generate, full_checkpoint=None if body.adapter_uri else False)
            samples = _to_sample_response_models(
                responses, prompt_token_ids_echoed=getattr(self, 'sampler_type', None) in ('sglang', 'sglang_async'))
            return types.SampleResponseModelList(samples=samples).model_dump()

        # Calculate metrics for queue scheduling. The body is wire-validated, so the
        # entries are models and ``input_ids`` is absent or a list of ints.
        input_tokens = sum(len(getattr(entry, 'input_ids', None) or ()) for entry in body.inputs)
        schedule = {}
        if submission is not None:
            schedule = dict(request_id=submission.request_id, submission_fingerprint=submission.fingerprint)
        elif request_id is not None:
            fingerprint = hashlib.sha256(f'{request.url.path}\n{body.model_dump_json()}'.encode()).hexdigest()
            schedule = dict(request_id=request_id, submission_fingerprint=fingerprint, track_execution=True)

        reply = await self.submit_concurrent_and_peek(
            _task,
            token=token,
            input_tokens=input_tokens,
            task_type='sample',
            execution_scope=request_execution_scope(request),
            training_id=training_id,
            **schedule)
        if request_id is not None:
            record = await self.state.get_future(request_id)
            if record is not None and record.get('submission_fingerprint') != fingerprint:
                raise RequestRejectedError('client_sample_id is already bound to a different sampler request')
        return reply

    @app.post('/twinkle/sample_to_data_plane', response_model=types.TaskEnvelope)
    async def sample_to_data_plane(
            request: Request,
            body: types.DataPlaneSampleRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:
        """Generate a complete group, store it server-side, and return a Task_Envelope
        whose result is the stored group's DataRef."""
        token = await self._on_request_start(request)
        if not self.data_plane.enabled:
            raise EndpointUnavailableError('sample_to_data_plane requires data_plane_url')
        # The deployment contract (sampler/app.py): only the *_async variants carry the
        # non-blocking submit/pause/stop interface this endpoint drives. submit() itself lives on
        # the Sampler base class, so a callable() probe was always True -- it admitted plain
        # vllm/sglang (which the contract says cannot back the data plane) and admitted torch,
        # which then failed inside the task instead of as a 4xx admission error here.
        if getattr(self, 'sampler_type', None) not in ('vllm_async', 'sglang_async'):
            raise EndpointUnavailableError('sampler_type must be vllm_async or sglang_async')

        adapter_path = None
        full_adapter_name = resolve_twinkle_adapter_name(request, body.adapter_name) or ''
        if body.adapter_uri:
            from twinkle_server.checkpoint import create_checkpoint_manager
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            _, adapter_path = checkpoint_manager.parse_adapter_uri(body.adapter_uri)

        inputs = (await self.data_plane.get(body.input_ref) if body.input_ref is not None else body.inputs)
        inputs = to_backend_inputs(inputs)

        params_dict = dict(body.sampling_params or {})
        params_dict['num_samples'] = body.num_samples
        params = SamplingParams.from_dict(params_dict)

        async def _generate_and_store():
            # The async engine owns generation concurrency, so the whole submit -> await -> store
            # sequence runs as one background future (outside the serial compute queue) and its
            # result is the DataRef. One submit per input (num_samples rides SamplingParams),
            # each handing back a future the handler awaits locally -- no per-status RPC.
            async def generate(lora_path):
                futures, request_ids = [], []
                submission = asyncio.create_task(self.call_backend(
                    _submit_group, self, inputs, params,
                    adapter_name=full_adapter_name, adapter_path=lora_path,
                    futures=futures, request_ids=request_ids))
                try:
                    await asyncio.shield(submission)
                except BaseException:
                    async def settle_submission():
                        try:
                            async with asyncio.timeout(self.task_queue_config.effective_execution_timeout):
                                await asyncio.shield(submission)
                        except BaseException as error:
                            if not submission.done():
                                self.sampling_guard.invalidate_weights(error)
                            if submission.done() and not submission.cancelled():
                                submission.exception()
                        loop = asyncio.get_running_loop()
                        waiters = [loop.run_in_executor(None, future.result) for future in futures]
                        await _abort_group(self, waiters, request_ids)

                    await _finish_cleanup(asyncio.create_task(settle_submission()))
                    raise
                return await _await_futures(self, futures, request_ids)

            responses = await sample_with_weights(self, adapter_path, generate)
            rows, tags = _build_rollout_rows_and_tags(
                responses,
                group_ids=body.group_ids,
                policy_version=body.policy_version,
                adapter_uri=body.adapter_uri,
            )
            ref = await self.data_plane.put(wire_trajectory(rows), kind='rollout', tags=tags)
            return ref.model_dump()

        return await self.submit_concurrent_and_peek(
            _generate_and_store,
            model_id=full_adapter_name or None,
            task_type='sample_to_data_plane',
            execution_scope=request_execution_scope(request))

    @app.post('/twinkle/encode', response_model=types.TaskEnvelope)
    async def encode(
            request: Request,
            body: types.EncodeRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:
        """Run a pooling forward (embedding / classify) and return the pooled output per input.

        The pooling counterpart of ``/twinkle/sample``: it accepts the same Trajectory / InputFeature
        ``inputs`` plus a ``pooling_params`` block, calls ``sampler.encode``, and returns one flat float
        list per input under ``data``. Only a sampler built with a pooling head (vLLM ``runner='pooling'``
        / SGLang ``is_embedding``) can serve it; a generation-only sampler raises inside the queued
        task, which comes back as a failed envelope.
        """
        token = await self._on_request_start(request)
        adapter_path = _deployed_adapter_uri(self, body.adapter_name, body.require_deployed_adapter)

        async def _task():
            inputs = to_backend_inputs(body.inputs)
            pooling_params = PoolingParams.from_dict(body.pooling_params) if body.pooling_params else None
            adapter_name = resolve_twinkle_adapter_name(request, body.adapter_name) or ''
            adapter_kwargs = {'adapter_path': adapter_path} if adapter_path else {}
            responses = await self.sampling_guard.run(
                lambda: self.call_backend(
                    self.sampler.encode, inputs, pooling_params, adapter_name=adapter_name, **adapter_kwargs))
            return {'data': [list(response.data) for response in responses]}

        return await self.submit_concurrent_and_peek(
            _task, token=token, input_tokens=0, task_type='encode', execution_scope=request_execution_scope(request))

    @app.post('/twinkle/unload_adapter_paths')
    async def unload_adapter_paths(
            request: Request,
            body: types.UnloadAdapterPathsRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> dict[str, str]:
        """Best-effort eviction of published LoRA snapshots from sampler caches."""
        token = await self._on_request_start(request)
        resolved_paths = []
        for adapter_path in body.adapter_paths:
            if adapter_path.startswith('twinkle://'):
                from twinkle_server.checkpoint import create_checkpoint_manager
                checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
                _, adapter_path = checkpoint_manager.parse_adapter_uri(adapter_path)
            resolved_paths.append(adapter_path)
        unload = getattr(self.sampler, 'unload_adapter_paths', None)
        if unload is not None:
            await self.sampling_guard.run(lambda: self.call_backend(unload, resolved_paths), exclusive=True)
        return {'status': 'ok'}

    @app.post('/twinkle/set_template', response_model=sampler_types.SamplerSetTemplateResponse)
    async def set_template(
            request: Request,
            body: sampler_types.SamplerSetTemplateRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> sampler_types.SamplerSetTemplateResponse:
        """Set the chat template for encoding Trajectory inputs.

        Reapplying a pinned configuration is idempotent; conflicting configurations are rejected.
        """
        if self._template_pinned:
            pinned = dict(json_safe(self._startup_template))
            template_cls = pinned.pop('template_cls')
            if 'template_spec' not in pinned:
                pinned.setdefault('model_id', self.model_id)
            requested = dict(body.init_kwargs)
            if body.template_cls == template_cls and not body.adapter_name and all(
                    key in pinned and pinned[key] == value for key, value in requested.items()):
                return sampler_types.SamplerSetTemplateResponse()
            raise RequestRejectedError('sampler template is pinned; a different template configuration cannot be applied')
        # Multi-tenant safety: this sampler replica is shared, and set_template mutates a single
        # self.template (it is not keyed per adapter), so one client's call would otherwise change the
        # encoding every other client sees. The guard above is what makes this safe: a deployment pins
        # its template at construction (SamplerArgs.template -> _template_pinned), so this mutable path is
        # only reachable for a deployment that deliberately did NOT pin one. The supported model is one
        # fixed template per sampler, set once at construction; a per-adapter/per-LoRA template would need
        # set_template to key by adapter, which is future work.
        with traced_operation('sampler.set_template'):
            await self.sampling_guard.run(
                lambda: self.call_backend(self.sampler.set_template, body.template_cls, **backend_kwargs(body)),
                exclusive=True)
        return sampler_types.SamplerSetTemplateResponse()

    @app.post('/twinkle/add_adapter_to_sampler', response_model=sampler_types.SamplerAddAdapterResponse)
    async def add_adapter_to_sampler(
            request: Request,
            body: sampler_types.SamplerAddAdapterRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> sampler_types.SamplerAddAdapterResponse:
        """Add a LoRA adapter to the sampler."""
        # Raised, not asserted: decidable from the request body alone, so it owes the caller
        # a real 400 rather than an AssertionError surfacing as a 500 -- and a bare assert
        # would vanish under `python -O`, letting an empty adapter_name reach the backend.
        if not body.adapter_name:
            raise RequestRejectedError('`adapter_name` is required and must be non-empty.')
        full_adapter_name = resolve_twinkle_adapter_name(request, body.adapter_name)

        def build_config():
            from peft import LoraConfig
            return LoraConfig(**body.config) if isinstance(body.config, dict) else body.config

        config = await asyncio.to_thread(build_config)

        with traced_operation('sampler.add_adapter_to_sampler', attrs={MODEL_ID: self.model_id}):
            await self.sampling_guard.run(
                lambda: self.call_backend(self.sampler.add_adapter_to_sampler, full_adapter_name, config),
                exclusive=True)

        return sampler_types.SamplerAddAdapterResponse(adapter_name=full_adapter_name)

    @app.post('/twinkle/apply_patch')
    async def apply_patch(
            body: sampler_types.SamplerApplyPatchRequest,
            self: SamplerManagement = Depends(self_fn),
    ) -> None:
        patch_cls = deserialize_object(body.patch_cls)
        with traced_operation('sampler.apply_patch'):
            await self.sampling_guard.run(
                lambda: self.call_backend(self.sampler.apply_patch, patch_cls, **backend_kwargs(body)), exclusive=True)

    @app.post('/twinkle/sample_stream')
    async def sample_stream(
            request: Request,
            body: types.SampleRequest,
            self: SamplerManagement = Depends(self_fn),
    ):
        """Stream token deltas as newline-delimited JSON.

        Each line is a JSON object: {"delta": "text", "finish_reason": null|"stop"|"length"}.

        Uses ``ray.util.queue.Queue`` to bridge the sampler's Actor process
        boundary — the sampler pushes deltas into the queue as they are
        generated, and this handler yields them to the HTTP response.
        """
        token = await self._on_request_start(request)

        adapter_name = body.adapter_name or ''
        full_adapter_name = resolve_twinkle_adapter_name(request, adapter_name) or ''

        if body.adapter_uri:
            from twinkle_server.checkpoint import create_checkpoint_manager
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            _, resolved_uri = checkpoint_manager.parse_adapter_uri(body.adapter_uri)
        else:
            resolved_uri = _deployed_adapter_uri(self, adapter_name, body.require_deployed_adapter)

        # Streaming accepts exactly one input; the shared seam enforces that and
        # returns a single parsed object. Its ValueError maps to the same 400 this
        # endpoint has always returned.
        try:
            inputs_parsed = to_backend_inputs(body.inputs, single=True)
        except ValueError as e:
            raise RequestRejectedError(str(e))

        params = None
        if body.sampling_params:
            params = SamplingParams.from_dict(body.sampling_params)

        from ray.util.queue import Queue

        from twinkle.utils.streaming import STREAM_SENTINEL

        request_id = f'req_{uuid.uuid4().hex}'
        actors = self.sampler._actors
        if not actors:

            async def _no_actor_generator():
                payload = task_error_payload('No available sampler actor', request_id=request_id, error_code=503)
                yield json.dumps(payload) + '\n'

            return StreamingResponse(_no_actor_generator(), media_type='application/x-ndjson')
        q = Queue(maxsize=128)
        actor = actors[0]

        async def stream_job():

            async def _stream_generation(adapter_path):
                # Retain the actor result, not merely the HTTP queue iterator.
                ref = actor.sample_stream_to_queue.remote(
                    q, inputs_parsed, params, adapter_name=full_adapter_name, adapter_path=adapter_path)
                try:
                    await ref
                except BaseException as error:
                    # An errored bridge cannot certify the inner engine request
                    # exited. Controller must confirm worker death before reuse.
                    self.sampling_guard.invalidate_weights(error)
                    raise

            try:
                await sample_with_weights(
                    self, resolved_uri, _stream_generation, full_checkpoint=None if body.adapter_uri else False)
            except Exception as error:
                try:
                    await q.put_async(error)
                    await q.put_async(STREAM_SENTINEL)
                except Exception:
                    pass

        self.request_runtime.start_stream_job(stream_job, execution_scope=request_execution_scope(request))
        return StreamingResponse(
            _stream_queue(
                q,
                STREAM_SENTINEL,
                request_id,
                self.task_queue_config.effective_execution_timeout,
            ),
            media_type='application/x-ndjson',
        )

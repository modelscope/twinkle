# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import os
import torch
from collections.abc import Callable
from fastapi import Depends, FastAPI, HTTPException, Request
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import ModelManagement

from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.lifecycle.submit import (backend_kwargs, checked_template_kwargs, input_metrics, run_submit,
                                             to_backend_inputs)
from twinkle_server.model.data_plane_inputs import (data_plane_request_shape, merge_forward_kwargs,
                                                    resolve_data_plane_model_inputs, select_output_rows)
from twinkle_server.validation import BackendCapability, assert_sampler_weights_supported

import twinkle.protocol.types as types
from twinkle.hub import HubOperation, resolve_model_id_alias
from twinkle.processor.trajectory import response_positions
from twinkle.protocol.serialize import deserialize_object
from twinkle.utils.logger import get_logger
from twinkle.utils.unsafe import trust_remote_code
from .checkpoint import (allow_checkpoint_peer_compute, resolve_checkpoint_load_path, restore_checkpoint_weights,
                         save_checkpoint_weights)

logger = get_logger()

#: Keys ``InputProcessor.to_tensor`` tensorizes unconditionally, so they keep riding tensors here.
_TENSOR_LIST_KEYS = ('position_ids', 'completion_mask', 'mm_token_type_ids', 'routed_experts')


def _bind_swift_template_spec(service, kwargs: dict, *, processor: bool = False) -> dict:
    allowed = {'template_spec', 'padding_free', 'padding_side', 'cp_partition_mode'} if processor else {'template_spec'}
    spec = kwargs.get('template_spec')
    model = spec.get('model') if isinstance(spec, dict) else None
    info = spec.get('model_info') if isinstance(spec, dict) else None
    model_id = model.get('model_id_or_dir') if isinstance(model, dict) else None
    if (kwargs.keys() - allowed or not isinstance(info, dict) or not isinstance(model_id, str)
            or resolve_model_id_alias(model_id) != service.base_model):
        raise RequestRejectedError('Swift template spec must use the deployed model and supported arguments')

    # ModelRef and model_type otherwise select which snapshot and Python loader the worker opens.
    from swift.dev.model.loader.base import match_model_type

    model_type = match_model_type(service._telemetry_base_model) or match_model_type(service.base_model)
    bound_spec = {
        **spec,
        'model': {
            'model_id_or_dir': service.base_model,
            'trust_remote_code': (service._startup_template or {}).get('trust_remote_code', trust_remote_code()),
        },
        'model_info': {
            **info, 'model_type': model_type
        },
    }
    return {**kwargs, 'template_spec': bound_spec}


def tensorize_flat_lists(inputs: dict) -> None:
    """Tensorize one backend input record's FLAT numeric lists, in place.

    The generic rule fires only when ``value[0]`` is a scalar: nested rows (e.g. reranker
    per-candidate token lists of differing lengths) must stay lists so the processor's
    per-candidate flatten can split them.
    """
    for key in inputs:
        value = inputs[key]
        if not isinstance(value, list) or not value:
            continue
        if isinstance(value[0], (int, float)) or key in _TENSOR_LIST_KEYS:
            inputs[key] = torch.tensor(value)


def _dp_metrics(self, body):
    """Scheduling metrics for inline data-parallel endpoints (forward / forward_backward)."""
    return input_metrics(self, body, data_parallel=True)


def _tokens_only_metrics(self, body):
    """Scheduling metrics for inline non-data-parallel endpoints (forward_only)."""
    return input_metrics(self, body, data_parallel=False)


def _data_plane_metrics(self, body):
    """Scheduling metrics derived from DataRef shape for *_from_data_plane endpoints."""
    input_tokens, batch_size = data_plane_request_shape(body)
    return {'input_tokens': input_tokens, 'batch_size': batch_size, 'data_world_size': self.data_world_size}


def _restore_teacher_topk(kwargs, inputs):
    indices = kwargs.get('teacher_topk_indices')
    logprobs = kwargs.get('teacher_topk_logprobs')
    if (not isinstance(indices, list) or not isinstance(logprobs, list) or len(indices) != len(inputs)
            or len(logprobs) != len(inputs) or not inputs or kwargs.get('teacher_logits') is not None):
        raise ValueError('Supply both Top-K teacher fields with one row per input, or teacher_logits alone.')

    token_rows, score_rows = [], []
    k = None
    row_mode = None
    for feature, token_row, score_row in zip(inputs, indices, logprobs, strict=True):
        tokens = torch.as_tensor(token_row, device='cpu')
        scores = torch.as_tensor(score_row, dtype=torch.float32, device='cpu')
        input_ids = feature.get('input_ids')
        positions = response_positions(feature)
        if tokens.shape[0] == len(input_ids):
            mode = 'dense'
        elif tokens.shape[0] == len(positions):
            mode = 'response'
        else:
            mode = None
        if (getattr(input_ids, 'ndim', None) != 1 or tokens.ndim != 2 or tokens.shape != scores.shape or mode is None
                or tokens.shape[1] < 2 or (k is not None and tokens.shape[1] != k)
                or (row_mode is not None and mode != row_mode)):
            raise ValueError('Top-K teacher rows must match the encoded input length or response frame '
                             'and share K >= 2 in one representation.')
        if tokens.dtype != torch.int64 or tokens.min() < 0 or not scores.isfinite().all():
            raise ValueError('Top-K teacher rows require nonnegative integer token IDs and finite logprobs.')
        k = tokens.shape[1]
        row_mode = mode
        token_rows.append(tokens)
        score_rows.append(scores)
    if row_mode == 'response':
        return dict(teacher_topk_indices=token_rows, teacher_topk_logprobs=score_rows)
    return dict(
        teacher_topk_indices=torch.nn.utils.rnn.pad_sequence(token_rows, batch_first=True),
        teacher_topk_logprobs=torch.nn.utils.rnn.pad_sequence(score_rows, batch_first=True))


def _register_model_twinkle_routes(app: FastAPI, self_fn: Callable[[], ModelManagement]) -> None:
    """Register all /twinkle/* routes; ``self_fn`` returns the current ModelManagement
    replica, resolved lazily via Depends at request time.
    """

    @app.get('/healthz')
    async def model_healthz(
            request: Request,
            self: ModelManagement = Depends(self_fn),
    ) -> dict:
        """Deep health probe: pings underlying model actors to verify liveness."""
        result = await self.check_model_health()
        if self._model_unhealthy or not result['healthy']:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=503, content=result)
        return result

    @app.post('/twinkle/create', response_model=types.CreateResponse)
    async def create(request: Request, body: types.CreateRequest,
                     self: ModelManagement = Depends(self_fn)) -> types.CreateResponse:
        raise RequestRejectedError('Training lifecycle operations must use the catalog endpoint')

    # Inline data / forward family.

    @app.post('/twinkle/forward', response_model=types.TaskEnvelope)
    async def forward(request: Request, body: types.ForwardRequest,
                      self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            ret = await self.call_backend(
                self.model.forward,
                inputs=to_backend_inputs(body.inputs),
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))
            return {'result': ret}

        return await run_submit(
            self,
            request,
            body,
            task_type='forward',
            backend_call=_call,
            metrics=_dp_metrics,
            capability=BackendCapability.Forward)

    @app.post('/twinkle/forward_only', response_model=types.TaskEnvelope)
    async def forward_only(
        request: Request, body: types.ForwardOnlyRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            inputs = to_backend_inputs(body.inputs)
            resolved_adapter_name = self.resolve_model_adapter_name(adapter_name)
            if body.continuation_token_ids is not None:
                encode = getattr(self.model, 'encode_scoring_inputs', None)
                if encode is None:
                    raise RequestRejectedError(
                        'This model service does not support continuation scoring.', error_code=422)
                inputs = await self.call_backend(
                    encode, inputs, body.continuation_token_ids, adapter_name=resolved_adapter_name)
            kwargs = backend_kwargs(body)
            if isinstance(kwargs.get('output_fields'), list):
                # Field names describe the operation, so DP must deliver them to every rank.
                kwargs['output_fields'] = tuple(kwargs['output_fields'])
            decision = kwargs.get('task') == 'decision' and kwargs.get('return_logits')
            num_records = len(inputs)
            if decision and not num_records:
                raise ValueError('Decision forward requires at least one record.')
            # Keep all data ranks in the forward, even if the tail is smaller than the mesh.
            if decision:
                padding = -num_records % self.data_world_size
                inputs = inputs + [inputs[-1].copy() for _ in range(padding)]
            ret = await self.call_backend(
                self.model.forward_only, inputs=inputs, adapter_name=resolved_adapter_name, **kwargs)
            if decision:
                counts = ret.get('counts')
                if counts is None or len(counts) != len(inputs):
                    raise ValueError('Decision forward must return one count per input record.')
                counts = counts[:num_records]
                ret = {key: ret[key][:sum(counts)] for key in ('logits', 'option_mask', 'kinds')}
                ret['counts'] = counts
            return {'result': ret}

        return await run_submit(
            self, request, body, task_type='forward_only', backend_call=_call, metrics=_tokens_only_metrics)

    @app.post('/twinkle/forward_backward', response_model=types.TaskEnvelope)
    async def forward_backward(
        request: Request, body: types.ForwardBackwardTaskRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):

            all_inputs = to_backend_inputs(body.inputs)
            # Packed groups stay whole (they are the unit the backend slices); the per-row
            # restores below address their members.
            rows = [row for group in all_inputs for row in (group if isinstance(group, list) else [group])]
            for inputs in rows:
                tensorize_flat_lists(inputs)
            kwargs = backend_kwargs(body)
            has_teacher_topk = 'teacher_topk_indices' in kwargs or 'teacher_topk_logprobs' in kwargs
            teacher_logits = kwargs.get('teacher_logits')
            if has_teacher_topk:
                kwargs.update(await asyncio.to_thread(_restore_teacher_topk, kwargs, rows))
            elif isinstance(teacher_logits, list):
                # Restore the dense GKD tensor on CPU before splitting the batch across workers.
                teacher_logits = await asyncio.to_thread(
                    torch.as_tensor, teacher_logits, dtype=torch.float32, device='cpu')
                if teacher_logits.ndim != 3 or teacher_logits.shape[0] != len(rows) or not teacher_logits.numel():
                    raise ValueError('teacher_logits must have shape [batch_size, sequence_length, vocab_size] '
                                     'with one row per input and non-empty sequence and vocabulary axes.')
                kwargs['teacher_logits'] = teacher_logits
            resolved_adapter_name = self.resolve_model_adapter_name(adapter_name)
            preflight = getattr(self.model, 'preflight_loss_inputs', None)
            if preflight is not None and (has_teacher_topk
                                          or any(key in kwargs for key in ('old_logps', 'ref_logps', 'advantages'))):
                # Full, unsliced batch on every rank: a loss alignment error must
                # fail all ranks before any of them enters its backward collective.
                await self.call_backend(preflight, inputs=all_inputs, adapter_name=resolved_adapter_name, **kwargs)
            elif preflight is None:
                logger.warning(
                    'Backend %s has no preflight_loss_inputs; a loss alignment error can still deadlock the DP peers.',
                    type(self.model).__name__)
            ret = await self.call_backend(
                self.model.forward_backward, inputs=all_inputs, adapter_name=resolved_adapter_name, **kwargs)
            return {'result': ret}

        return await run_submit(
            self, request, body, task_type='forward_backward', backend_call=_call, metrics=_dp_metrics)

    @app.post('/twinkle/calculate_loss', response_model=types.TaskEnvelope)
    async def calculate_loss(
        request: Request, body: types.AdapterRequest, self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            ret = await self.call_backend(
                self.model.calculate_loss,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))
            return {'result': ret}

        return await run_submit(
            self,
            request,
            body,
            task_type='calculate_loss',
            backend_call=_call,
            capability=BackendCapability.CalculateLoss)

    @app.post('/twinkle/backward', response_model=types.TaskEnvelope)
    async def backward(request: Request, body: types.AdapterRequest,
                       self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.backward, adapter_name=self.resolve_model_adapter_name(adapter_name), **backend_kwargs(body))

        return await run_submit(
            self, request, body, task_type='backward', backend_call=_call, capability=BackendCapability.Backward)

    @app.post('/twinkle/streaming_unsupported_reason', response_model=types.TaskEnvelope)
    async def streaming_unsupported_reason(
            request: Request,
            body: types.AdapterRequest,
            self: ModelManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            operation = getattr(self.model, 'streaming_unsupported_reason', None)
            if operation is None:
                return {'result': 'This backend does not expose chunked streaming capability checks.'}
            reason = await self.call_backend(
                operation,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
            )
            return {'result': reason}

        return await run_submit(self, request, body, task_type='streaming_unsupported_reason', backend_call=_call)

    @app.post('/twinkle/cancel_streaming_update', response_model=types.TaskEnvelope)
    async def cancel_streaming_update(
            request: Request,
            body: types.AdapterRequest,
            self: ModelManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            operation = getattr(self.model, 'cancel_streaming_update', None)
            if operation is not None:
                await self.call_backend(
                    operation,
                    adapter_name=self.resolve_model_adapter_name(adapter_name),
                )

        return await run_submit(self, request, body, task_type='cancel_streaming_update', backend_call=_call)

    # Data-plane forward family (DataRef inputs; response only enters the contract).

    @app.post('/twinkle/forward_from_data_plane', response_model=types.TaskEnvelope)
    async def forward_from_data_plane(
        request: Request, body: types.DataPlaneForwardRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            raw_inputs, field_kwargs = await resolve_data_plane_model_inputs(body, self.data_plane)
            kwargs = merge_forward_kwargs(backend_kwargs(body), field_kwargs)
            ret = await self.call_backend(
                self.model.forward,
                inputs=to_backend_inputs(raw_inputs),
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **kwargs)
            return {'result': ret}

        return await run_submit(
            self,
            request,
            body,
            task_type='forward_from_data_plane',
            backend_call=_call,
            metrics=_data_plane_metrics,
            capability=BackendCapability.Forward)

    @app.post('/twinkle/forward_only_from_data_plane', response_model=types.TaskEnvelope)
    async def forward_only_from_data_plane(
        request: Request, body: types.DataPlaneForwardOnlyRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            raw_inputs, field_kwargs = await resolve_data_plane_model_inputs(body, self.data_plane)
            inputs = to_backend_inputs(raw_inputs)
            kwargs = merge_forward_kwargs(backend_kwargs(body), field_kwargs)
            ret = await self.call_backend(
                self.model.forward_only,
                inputs=inputs,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **kwargs)
            if body.output_ref is not None:
                rows = select_output_rows(ret, batch_size=len(inputs), output_fields=body.output_fields)
                output_ref = await self.data_plane.append(body.output_ref, rows)
                return {'result': output_ref.model_dump()}
            return {'result': ret}

        return await run_submit(
            self,
            request,
            body,
            task_type='forward_only_from_data_plane',
            backend_call=_call,
            metrics=_data_plane_metrics)

    @app.post('/twinkle/forward_backward_from_data_plane', response_model=types.TaskEnvelope)
    async def forward_backward_from_data_plane(
        request: Request, body: types.DataPlaneForwardRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            raw_inputs, field_kwargs = await resolve_data_plane_model_inputs(body, self.data_plane)
            kwargs = merge_forward_kwargs(backend_kwargs(body), field_kwargs)
            inputs = to_backend_inputs(raw_inputs)
            resolved_adapter_name = self.resolve_model_adapter_name(adapter_name)
            preflight = getattr(self.model, 'preflight_loss_inputs', None)
            if preflight is not None and any(key in kwargs for key in ('old_logps', 'ref_logps', 'advantages')):
                await self.call_backend(preflight, inputs=inputs, adapter_name=resolved_adapter_name, **kwargs)
            elif preflight is None:
                logger.warning(
                    'Backend %s has no preflight_loss_inputs; a loss alignment error can still deadlock the DP peers.',
                    type(self.model).__name__)
            ret = await self.call_backend(
                self.model.forward_backward, inputs=inputs, adapter_name=resolved_adapter_name, **kwargs)
            return {'result': ret}

        return await run_submit(
            self,
            request,
            body,
            task_type='forward_backward_from_data_plane',
            backend_call=_call,
            metrics=_data_plane_metrics)

    # Optimizer / control plane.

    @app.post('/twinkle/clip_grad_norm', response_model=types.TaskEnvelope)
    async def clip_grad_norm(
        request: Request, body: types.ClipGradNormRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            ret = await self.call_backend(
                self.model.clip_grad_norm,
                max_grad_norm=body.max_grad_norm,
                norm_type=body.norm_type,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))
            return {'result': str(ret)}

        return await run_submit(self, request, body, task_type='clip_grad_norm', backend_call=_call)

    @app.post('/twinkle/step', response_model=types.TaskEnvelope)
    async def step(request: Request, body: types.StepRequest,
                   self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.step, adapter_name=self.resolve_model_adapter_name(adapter_name), **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='step', backend_call=_call)

    @app.post('/twinkle/zero_grad', response_model=types.TaskEnvelope)
    async def zero_grad(request: Request, body: types.AdapterRequest,
                        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.zero_grad,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='zero_grad', backend_call=_call)

    @app.post('/twinkle/lr_step', response_model=types.TaskEnvelope)
    async def lr_step(request: Request, body: types.LrStepRequest,
                      self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.lr_step, adapter_name=self.resolve_model_adapter_name(adapter_name), **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='lr_step', backend_call=_call)

    @app.post('/twinkle/clip_grad_and_step', response_model=types.TaskEnvelope)
    async def clip_grad_and_step(
        request: Request, body: types.ClipGradAndStepRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            # Older twinkle-kit request models do not declare this optional field.
            return_metrics = getattr(body, 'return_metrics', False)
            model_adapter = self.resolve_model_adapter_name(adapter_name)
            await self.call_backend(
                self.model.clip_grad_and_step,
                max_grad_norm=body.max_grad_norm,
                norm_type=body.norm_type,
                adapter_name=model_adapter,
                **backend_kwargs(body))
            if return_metrics:
                metrics = await self.call_backend(
                    self.model.calculate_metric, is_training=True, adapter_name=model_adapter)
                return {'result': metrics}

        return await run_submit(self, request, body, task_type='clip_grad_and_step', backend_call=_call)

    @app.post('/twinkle/get_train_configs', response_model=types.TaskEnvelope)
    async def get_train_configs(
        request: Request, body: types.AdapterRequest, self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            ret = await self.call_backend(
                self.model.get_train_configs,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))
            return {'result': ret}

        return await run_submit(self, request, body, task_type='get_train_configs', backend_call=_call)

    @app.post('/twinkle/task_head_temperatures', response_model=types.TaskEnvelope)
    async def task_head_temperatures(
        request: Request, body: types.TaskHeadTemperaturesRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            operation = getattr(self.model, 'task_head_temperatures', None)
            if operation is None:
                raise RequestRejectedError('This backend does not expose task-head temperatures.', error_code=422)
            return await self.call_backend(
                operation,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                update=None if body.update is None else body.update.model_dump())

        return await run_submit(self, request, body, task_type='task_head_temperatures', backend_call=_call)

    @app.post('/twinkle/set_loss', response_model=types.TaskEnvelope)
    async def set_loss(request: Request, body: types.SetLossRequest,
                       self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_loss,
                body.loss_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='set_loss', backend_call=_call)

    @app.post('/twinkle/set_optimizer', response_model=types.TaskEnvelope)
    async def set_optimizer(
        request: Request, body: types.SetOptimizerRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_optimizer,
                body.optimizer_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='set_optimizer', backend_call=_call)

    @app.post('/twinkle/set_lr_scheduler', response_model=types.TaskEnvelope)
    async def set_lr_scheduler(
        request: Request, body: types.SetLrSchedulerRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_lr_scheduler,
                body.scheduler_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='set_lr_scheduler', backend_call=_call)

    @app.post('/twinkle/set_template', response_model=types.TaskEnvelope)
    async def set_template(
        request: Request, body: types.SetTemplateRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        kwargs = checked_template_kwargs(body.template_cls, backend_kwargs(body))
        if body.template_cls == 'SwiftTemplate':
            kwargs = _bind_swift_template_spec(self, kwargs)

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_template,
                body.template_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **kwargs)

        return await run_submit(self, request, body, task_type='set_template', backend_call=_call)

    @app.post('/twinkle/set_processor', response_model=types.TaskEnvelope)
    async def set_processor(
        request: Request, body: types.SetProcessorRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        kwargs = checked_template_kwargs(body.processor_cls, backend_kwargs(body), processor=True)
        if body.processor_cls == 'DevInputProcessor':
            kwargs = _bind_swift_template_spec(self, kwargs, processor=True)

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_processor,
                body.processor_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **kwargs)

        return await run_submit(self, request, body, task_type='set_processor', backend_call=_call)

    @app.post('/twinkle/add_metric', response_model=types.TaskEnvelope)
    async def add_metric(request: Request, body: types.AddMetricRequest,
                         self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            metric_cls = deserialize_object(body.metric_cls)
            await self.call_backend(
                self.model.add_metric,
                metric_cls,
                is_training=body.is_training,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='add_metric', backend_call=_call)

    @app.post('/twinkle/apply_patch', response_model=types.TaskEnvelope)
    async def apply_patch(
        request: Request, body: types.ApplyPatchRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            patch_cls = deserialize_object(body.patch_cls)
            await self.call_backend(
                self.model.apply_patch,
                patch_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='apply_patch', backend_call=_call)

    @app.post('/twinkle/calculate_metric', response_model=types.TaskEnvelope)
    async def calculate_metric(
        request: Request, body: types.CalculateMetricRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            ret = await self.call_backend(
                self.model.calculate_metric,
                is_training=body.is_training,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))
            return {'result': ret}

        return await run_submit(self, request, body, task_type='calculate_metric', backend_call=_call)

    # Checkpoint I/O (need the caller token).

    @app.post('/twinkle/save', response_model=types.TaskEnvelope)
    async def save(request: Request, body: types.SaveRequest,
                   self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token)
            save_weights = partial(
                save_checkpoint_weights,
                self,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                save_optimizer=body.save_optimizer,
                **backend_kwargs(body))
            if body.is_sampler:
                twinkle_path, checkpoint_dir = await checkpoint_manager.save_sampler(
                    adapter_name, body.name, save_weights)
            else:
                twinkle_path, checkpoint_dir = await checkpoint_manager.save_training(
                    adapter_name,
                    body.name,
                    save_weights,
                    allow_peer_compute=allow_checkpoint_peer_compute(self, body.save_optimizer))
            return {'twinkle_path': twinkle_path, 'checkpoint_dir': checkpoint_dir}

        if body.is_sampler:
            assert_sampler_weights_supported(self)
        return await run_submit(self, request, body, task_type='save', backend_call=_call, checkpoint_kind='save')

    @app.post('/twinkle/load', response_model=types.TaskEnvelope)
    async def load(request: Request, body: types.LoadRequest,
                   self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token)
            resolved = await resolve_checkpoint_load_path(checkpoint_manager, body.name)
            model_adapter = self.resolve_model_adapter_name(adapter_name)
            await restore_checkpoint_weights(
                self,
                'load',
                managed_directory=resolved.managed_directory,
                name=resolved.checkpoint_name,
                output_dir=resolved.checkpoint_dir,
                adapter_name=model_adapter,
                load_optimizer=body.load_optimizer,
                token=token,
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='load', backend_call=_call, checkpoint_kind='restore')

    @app.post('/twinkle/resume_from_checkpoint', response_model=types.TaskEnvelope)
    async def resume_from_checkpoint(
        request: Request, body: types.ResumeFromCheckpointRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token)
            resolved = await resolve_checkpoint_load_path(checkpoint_manager, body.name)
            model_adapter = self.resolve_model_adapter_name(adapter_name)
            checkpoint_dir = resolved.managed_directory or resolved.checkpoint_name
            if resolved.managed_directory is None and not await asyncio.to_thread(os.path.isdir, checkpoint_dir):
                # A Hub repo id: the network I/O of its download stays off the event loop.
                checkpoint_dir = await asyncio.to_thread(HubOperation.download_model, checkpoint_dir, token=token)
            ret = await restore_checkpoint_weights(
                self,
                'resume_from_checkpoint',
                checkpoint_dir,
                managed_directory=resolved.managed_directory,
                resume_only_model=body.resume_only_model,
                adapter_name=model_adapter)
            return {'result': ret}

        return await run_submit(self, request, body, task_type='resume', backend_call=_call, checkpoint_kind='restore')

    # Adapter lifecycle (create / drop the adapter itself: no resource assert).

    @app.post('/twinkle/remove_adapter', response_model=types.TaskEnvelope)
    async def remove_adapter(
        request: Request, body: types.AdapterRequest, self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:
        raise RequestRejectedError('Training lifecycle operations must use the catalog endpoint')

    @app.post('/twinkle/add_adapter_to_model', response_model=types.TaskEnvelope)
    async def add_adapter_to_model(
            request: Request,
            body: types.AddAdapterRequest,
            self: ModelManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:
        raise RequestRejectedError('Training lifecycle operations must use the catalog endpoint')

    @app.post('/twinkle/stop_training', response_model=types.TaskEnvelope)
    async def stop_training(request: Request, body: types.AdapterRequest,
                            self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:
        # Owner-side stop lives on the pool router (wildcard /twinkle/{endpoint} -> native_request);
        # the model app rejects lifecycle operations like its create/add_adapter siblings.
        raise RequestRejectedError('Training lifecycle operations must use the catalog endpoint')

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Twinkle-native routes for the Model deployment.

Registered by ``_register_model_twinkle_routes(app, self_fn)`` -- module-level route
registration closing over ``self_fn`` via ``Depends``, not a mixin: there is no
inheritance relationship with the deployment class. All queued endpoints are prefixed
/twinkle/... and return a Task_Envelope via the shared ``run_submit`` judgment sequence:
the handler submits work and returns immediately, and the client's Client_Future_Layer
resolves the envelope to a terminal state. ``self_fn`` is injected via FastAPI Depends to
obtain the ModelManagement instance at request time.
"""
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

import twinkle.protocol.types as types
from twinkle.protocol.serialize import deserialize_object
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.lifecycle.submit import backend_kwargs, input_metrics, run_submit, to_backend_inputs
from twinkle_server.model.data_plane_inputs import (data_plane_request_shape, merge_forward_kwargs,
                                                    resolve_data_plane_model_inputs, select_output_rows)
from twinkle_server.validation import BackendCapability, assert_sampler_weights_supported
from twinkle.utils.logger import get_logger
from .checkpoint import restore_checkpoint_weights, save_checkpoint_weights

logger = get_logger()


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
    if (not isinstance(indices, list) or not isinstance(logprobs, list)
            or len(indices) != len(inputs) or len(logprobs) != len(inputs) or not inputs
            or kwargs.get('teacher_logits') is not None):
        raise ValueError('Supply both Top-K teacher fields with one row per input, or teacher_logits alone.')

    token_rows, score_rows = [], []
    k = None
    for feature, token_row, score_row in zip(inputs, indices, logprobs, strict=True):
        tokens = torch.as_tensor(token_row, device='cpu')
        scores = torch.as_tensor(score_row, dtype=torch.float32, device='cpu')
        input_ids = feature.get('input_ids')
        if (getattr(input_ids, 'ndim', None) != 1 or tokens.ndim != 2 or tokens.shape != scores.shape
                or tokens.shape[0] != len(input_ids) or tokens.shape[1] < 2
                or (k is not None and tokens.shape[1] != k)):
            raise ValueError('Top-K teacher rows must match the encoded input length and share K >= 2.')
        if tokens.dtype != torch.int64 or tokens.min() < 0 or not scores.isfinite().all():
            raise ValueError('Top-K teacher rows require nonnegative integer token IDs and finite logprobs.')
        k = tokens.shape[1]
        token_rows.append(tokens)
        score_rows.append(scores)
    return dict(teacher_topk_indices=torch.nn.utils.rnn.pad_sequence(token_rows, batch_first=True),
                teacher_topk_logprobs=torch.nn.utils.rnn.pad_sequence(score_rows, batch_first=True))


def _register_model_twinkle_routes(app: FastAPI, self_fn: Callable[[], ModelManagement]) -> None:
    """Register all /twinkle/* routes on the given FastAPI app.

    self_fn is a zero-argument callable that returns the current ModelManagement
    replica instance. It is wired in via Depends so it is resolved lazily at request time.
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

    # ------------------------------------------------------------------ #
    # Inline data / forward family
    # ------------------------------------------------------------------ #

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
                    raise RequestRejectedError('This model service does not support continuation scoring.',
                                               error_code=422)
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
                self.model.forward_only,
                inputs=inputs,
                adapter_name=resolved_adapter_name,
                **kwargs)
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

            def first_element(data):
                while isinstance(data, list):
                    if len(data) == 0:
                        return None
                    data = data[0]
                return data

            all_inputs = to_backend_inputs(body.inputs)
            for inputs in all_inputs:
                for key in inputs:
                    if isinstance(inputs[key], list) and isinstance(first_element(inputs[key]), (int, float)):
                        inputs[key] = torch.tensor(inputs[key])
            kwargs = backend_kwargs(body)
            has_teacher_topk = 'teacher_topk_indices' in kwargs or 'teacher_topk_logprobs' in kwargs
            teacher_logits = kwargs.get('teacher_logits')
            if has_teacher_topk:
                kwargs.update(await asyncio.to_thread(_restore_teacher_topk, kwargs, all_inputs))
            elif isinstance(teacher_logits, list):
                # Restore the dense GKD tensor on CPU before splitting the batch across workers.
                teacher_logits = await asyncio.to_thread(torch.as_tensor, teacher_logits, dtype=torch.float32,
                                                         device='cpu')
                if teacher_logits.ndim != 3 or teacher_logits.shape[0] != len(all_inputs) or not teacher_logits.numel():
                    raise ValueError('teacher_logits must have shape [batch_size, sequence_length, vocab_size] '
                                     'with one row per input and non-empty sequence and vocabulary axes.')
                kwargs['teacher_logits'] = teacher_logits
            resolved_adapter_name = self.resolve_model_adapter_name(adapter_name)
            preflight = getattr(self.model, 'preflight_loss_inputs', None)
            if preflight is not None and (has_teacher_topk or any(
                    key in kwargs for key in ('old_logps', 'ref_logps', 'advantages'))):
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

    # ------------------------------------------------------------------ #
    # Data-plane forward family (DataRef inputs; response only enters the contract)
    # ------------------------------------------------------------------ #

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

    # ------------------------------------------------------------------ #
    # Optimizer / control plane
    # ------------------------------------------------------------------ #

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
            await self.call_backend(
                self.model.clip_grad_and_step,
                max_grad_norm=body.max_grad_norm,
                norm_type=body.norm_type,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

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
        request: Request, body: types.TaskHeadTemperaturesRequest, self: ModelManagement = Depends(self_fn)
    ) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            operation = getattr(self.model, 'task_head_temperatures', None)
            if operation is None:
                raise RequestRejectedError('This backend does not expose task-head temperatures.', error_code=422)
            return await self.call_backend(
                operation, adapter_name=self.resolve_model_adapter_name(adapter_name),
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

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_template,
                body.template_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

        return await run_submit(self, request, body, task_type='set_template', backend_call=_call)

    @app.post('/twinkle/set_processor', response_model=types.TaskEnvelope)
    async def set_processor(
        request: Request, body: types.SetProcessorRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            await self.call_backend(
                self.model.set_processor,
                body.processor_cls,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                **backend_kwargs(body))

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

    # ------------------------------------------------------------------ #
    # Checkpoint I/O (need the caller token)
    # ------------------------------------------------------------------ #

    @app.post('/twinkle/save', response_model=types.TaskEnvelope)
    async def save(request: Request, body: types.SaveRequest,
                   self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            save_weights = partial(
                save_checkpoint_weights,
                self,
                adapter_name=self.resolve_model_adapter_name(adapter_name),
                save_optimizer=body.save_optimizer,
                **backend_kwargs(body))
            save_checkpoint = checkpoint_manager.save_sampler if body.is_sampler else checkpoint_manager.save_training
            twinkle_path, checkpoint_dir = await save_checkpoint(adapter_name, body.name, save_weights)
            return {'twinkle_path': twinkle_path, 'checkpoint_dir': checkpoint_dir}

        if body.is_sampler:
            assert_sampler_weights_supported(self)
        return await run_submit(self, request, body, task_type='save', backend_call=_call,
                                checkpoint_kind='sampler' if body.is_sampler else 'training')

    @app.post('/twinkle/load', response_model=types.TaskEnvelope)
    async def load(request: Request, body: types.LoadRequest,
                   self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            resolved = checkpoint_manager.resolve_load_path(body.name)
            model_adapter = self.resolve_model_adapter_name(adapter_name)
            kwargs = backend_kwargs(body)
            fallback = partial(
                self.call_backend,
                self.model.load,
                name=resolved.checkpoint_name,
                output_dir=resolved.checkpoint_dir,
                adapter_name=model_adapter,
                load_optimizer=body.load_optimizer,
                token=token,
                **kwargs)
            checkpoint_dir = (
                os.path.join(resolved.checkpoint_dir, resolved.checkpoint_name) if resolved.is_twinkle_path else None
            )
            await restore_checkpoint_weights(
                self, checkpoint_dir=checkpoint_dir, resume=False, fallback=fallback,
                load_optimizer=body.load_optimizer, adapter_name=model_adapter, **kwargs)

        return await run_submit(self, request, body, task_type='load', backend_call=_call,
                                checkpoint_kind='restore' if body.name.startswith('twinkle://') else None)

    @app.post('/twinkle/resume_from_checkpoint', response_model=types.TaskEnvelope)
    async def resume_from_checkpoint(
        request: Request, body: types.ResumeFromCheckpointRequest,
        self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:

        async def _call(self, body, adapter_name, token):
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            checkpoint_dir = checkpoint_manager.resolve_checkpoint_dir(body.name)
            model_adapter = self.resolve_model_adapter_name(adapter_name)
            fallback = partial(self.call_backend, self.model.resume_from_checkpoint, checkpoint_dir,
                               resume_only_model=body.resume_only_model, adapter_name=model_adapter)
            ret = await restore_checkpoint_weights(
                self, checkpoint_dir=checkpoint_dir if body.name.startswith('twinkle://') else None,
                resume=True, fallback=fallback, load_optimizer=not body.resume_only_model, adapter_name=model_adapter)
            return {'result': ret}

        return await run_submit(
            self, request, body, task_type='resume', backend_call=_call,
            checkpoint_kind='restore' if body.name.startswith('twinkle://') else None)

    # ------------------------------------------------------------------ #
    # Adapter lifecycle (create / drop the adapter itself: no resource assert)
    # ------------------------------------------------------------------ #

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
    async def stop_training(
        request: Request, body: types.AdapterRequest, self: ModelManagement = Depends(self_fn)) -> types.TaskEnvelope:
        # Owner-side stop lives on the pool router (wildcard /twinkle/{endpoint} -> native_request);
        # the model app rejects lifecycle operations like its create/add_adapter siblings.
        raise RequestRejectedError('Training lifecycle operations must use the catalog endpoint')

    # ------------------------------------------------------------------ #
    # Hub upload (pure I/O -> background task; state-tracked via Retrieve_Endpoint)
    # ------------------------------------------------------------------ #

    @app.post('/twinkle/upload_to_hub', response_model=types.TaskEnvelope)
    async def upload_to_hub(
            request: Request,
            body: types.UploadToHubRequest,
            self: ModelManagement = Depends(self_fn),
    ) -> types.TaskEnvelope:
        token = await self._on_request_start(request)

        async def _task():
            checkpoint_manager = create_checkpoint_manager(token, client_type='twinkle')
            await self.call_backend(
                self.model.upload_to_hub,
                checkpoint_dir=checkpoint_manager.resolve_upload_dir(body.checkpoint_dir),
                hub_model_id=body.hub_model_id,
                hub_token=body.hub_token or token,
                async_upload=False,
            )

        return await self.submit_background_and_peek(_task, task_type='upload_to_hub')

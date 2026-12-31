# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import importlib
import uuid
from collections.abc import Callable, Mapping
from fastapi import Depends, FastAPI, HTTPException, Request
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import ProcessorManagement

from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.middleware.auth import get_session_id_from_request, get_token_from_request
from twinkle_server.telemetry.correlation import SESSION_ID, TENANT_FINGERPRINT
from twinkle_server.telemetry.tracing import traced_operation

import twinkle.protocol.types as types
from twinkle.protocol.json_utils import json_safe
from twinkle.protocol.serialize import deserialize_object
from twinkle.protocol.types.data import encode_tensor_fields
from twinkle.protocol.types.processor import DATALOADER_TENSORS_V1, H_DATALOADER_TENSORS
from twinkle.utils.logger import get_logger

logger = get_logger()

_PROCESSOR_TYPES = ['dataset', 'dataloader', 'preprocessor', 'processor', 'reward', 'template', 'weight_loader']


def _encode_loader_batch(batch, tensor_fields, indices=()):
    if isinstance(batch, (list, tuple)):
        return [_encode_loader_batch(item, tensor_fields, (*indices, i)) for i, item in enumerate(batch)]
    if not isinstance(batch, Mapping):
        return batch
    row = dict(batch)
    tensor_fields.extend((indices, key) for key in encode_tensor_fields(row))
    return row


def _register_processor_routes(app: FastAPI, self_fn: Callable[[], ProcessorManagement]) -> None:
    """Register all /twinkle/* processor routes; ``self_fn`` returns the current
    ProcessorManagement replica, resolved lazily via Depends at request time.
    """

    @app.post('/twinkle/create', response_model=types.ProcessorCreateResponse)
    async def create(
        request: Request, body: types.ProcessorCreateRequest,
        self: ProcessorManagement = Depends(self_fn)) -> types.ProcessorCreateResponse:
        await self._ensure_resource_cleanup_started()

        processor_type_name = body.processor_type
        class_type = body.class_type
        _kwargs = dict(body.init_kwargs)

        # Request-body-decidable rejections (4xx, no task record), not asserts: python -O strips
        # asserts, and even with them on the failure shape was AssertionError -> 500.
        if processor_type_name not in _PROCESSOR_TYPES:
            raise RequestRejectedError(f'Invalid processor type: {processor_type_name}')
        processor_module = importlib.import_module(f'twinkle.{processor_type_name}')
        if not hasattr(processor_module, class_type):
            raise RequestRejectedError(f'Class {class_type} not found in {processor_type_name}')

        token = get_token_from_request(request)
        session_id = get_session_id_from_request(request)
        processor_id = str(uuid.uuid4().hex)

        # Reject malformed registrations before touching shared quota state.
        self._validate_registration(processor_id, token, session_id)
        await self.state.reserve_processor_quota(
            token,
            processor_id,
            session_id,
            limit=self._per_token_processor_limit,
            lease_seconds=self._processor_quota_lease_seconds,
        )

        try:
            self.register_resource(processor_id, token, session_id)

            _kwargs.pop('remote_group', None)
            _kwargs.pop('device_mesh', None)

            resolved_kwargs = {}
            for key, value in _kwargs.items():
                if isinstance(value, str) and value.startswith('pid:'):
                    ref_id = value[4:]
                    resolved_kwargs[key] = self.resource_dict[ref_id]
                else:
                    value = deserialize_object(value)
                    resolved_kwargs[key] = value

            # Instantiate in a thread: blocking the event loop would starve the session-liveness
            # coroutines submitted by the countdown thread via run_coroutine_threadsafe.
            _remote_group = self.device_group.name
            _device_mesh = self.device_mesh

            def _do_create():
                return getattr(processor_module, class_type)(
                    remote_group=_remote_group, device_mesh=_device_mesh, instance_id=processor_id, **resolved_kwargs)

            # Span the primary processor.create op with user and session correlation.
            with traced_operation(
                    f'processor.create.{processor_type_name}.{class_type}',
                    attrs={
                        TENANT_FINGERPRINT: getattr(request.state, 'tenant_fingerprint', None),
                        SESSION_ID: session_id,
                    }):
                processor = await asyncio.get_running_loop().run_in_executor(None, _do_create)
            self.resource_dict[processor_id] = processor
        except Exception:
            self.resource_dict.pop(processor_id, None)
            self.unregister_resource(processor_id)
            try:
                await self.state.release_processor_quota(
                    token,
                    processor_id,
                    lease_seconds=self._processor_quota_lease_seconds,
                )
            except Exception as release_error:
                logger.warning('Failed to release processor quota after create failure for %s: %r', processor_id,
                               release_error)
            raise
        return types.ProcessorCreateResponse(processor_id='pid:' + processor_id)

    @app.post('/twinkle/call', response_model=types.ProcessorCallResponse, response_model_exclude_unset=True)
    async def call(
        request: Request, body: types.ProcessorCallRequest,
        self: ProcessorManagement = Depends(self_fn)) -> types.ProcessorCallResponse:
        await self._ensure_resource_cleanup_started()

        processor_id = body.processor_id
        function_name = body.function
        _kwargs = dict(body.call_kwargs)
        if function_name == 'set_template' and _kwargs.get('template_spec') is not None:
            name = _kwargs.get('template_func', _kwargs.get('template_cls'))
            if not isinstance(name, str) or not name.isidentifier():
                raise RequestRejectedError('HTTP TemplateSpec setup requires a registered template class name')
        processor_id = processor_id[4:]
        self.assert_resource_exists(processor_id)
        processor = self.resource_dict.get(processor_id)
        function = getattr(processor, function_name, None)

        assert function is not None, f'`{function_name}` not found in {processor.__class__}'
        assert hasattr(function, '_execute'), f'Cannot call inner method of {processor.__class__}'

        resolved_kwargs = {}
        for key, value in _kwargs.items():
            if isinstance(value, str) and value.startswith('pid:'):
                ref_id = value[4:]
                resolved_kwargs[key] = self.resource_dict[ref_id]
            else:
                value = deserialize_object(value)
                resolved_kwargs[key] = value

        encode_batch = function_name == '__next__' and request.headers.get(
            H_DATALOADER_TENSORS) == DATALOADER_TENSORS_V1
        tensor_fields = []

        # Run in a thread; StopIteration cannot cross coroutine boundaries (Python 3.7+ turns
        # it into RuntimeError), so capture it as a sentinel tuple.
        def _do_call():
            try:
                result = function(**resolved_kwargs)
                # The HTTP wire carries plain values only: materialise nested remote handles
                # (ObjectRef / LazyCollect) here, at the serialization boundary.
                from twinkle.infra._ray import RayHelper
                (result, ), _ = RayHelper.do_get_and_collect([result], {})
                if encode_batch:
                    result = _encode_loader_batch(result, tensor_fields)
                return False, json_safe(result)
            except StopIteration:
                return True, None

        # Span the primary processor.call op so each invocation is observable.
        with traced_operation(
                f'processor.call.{function_name}',
                attrs={TENANT_FINGERPRINT: getattr(request.state, 'tenant_fingerprint', None)},
        ):
            is_exhausted, result = await asyncio.get_running_loop().run_in_executor(None, _do_call)

        if function_name == '__next__':
            if is_exhausted:
                # HTTP 410 Gone signals iterator exhausted
                raise HTTPException(status_code=410, detail='Iterator exhausted')
            if tensor_fields:
                return types.ProcessorCallResponse(result=result, tensor_fields=tensor_fields)

        if function_name == '__iter__':
            return types.ProcessorCallResponse(result='ok')
        return types.ProcessorCallResponse(result=result)

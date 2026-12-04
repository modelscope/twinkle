# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Tinker-compatible gateway handlers.

All endpoints are prefixed /* and registered via _register_gateway_tinker_routes(app, self_fn).
self_fn is injected via FastAPI Depends to obtain the GatewayServer instance at request time.
"""
from __future__ import annotations
import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from tinker import types

if TYPE_CHECKING:
    from .app import GatewayServer

from twinkle.hub import HubOperation
from twinkle_server.checkpoint import TrainingRunManager, create_checkpoint_manager
from twinkle_server.lifecycle.envelope import error_payload_from_failure
from twinkle_server.lifecycle.sampling_target import resolve_tinker_sampling_target
from twinkle_server.middleware.auth import get_token_from_request
from .use_cases import delete_checkpoint, poll_future

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


def _tinker_error_from_failure(stored: Any, *, request_id: str) -> dict[str, Any]:
    """Serialize the shared failure presentation with Tinker's field names."""
    return error_payload_from_failure(stored, request_id=request_id).model_dump(mode='json', exclude_none=True)


def _tinker_checkpoint(record: dict[str, Any]) -> types.Checkpoint:
    return types.Checkpoint(**record, tinker_path=record['twinkle_path'])


def _tinker_training_run(run) -> types.TrainingRun:
    fields = run.model_dump()
    for field in ('last_checkpoint', 'last_sampler_checkpoint'):
        if fields.get(field) is not None:
            fields[field] = _tinker_checkpoint(fields[field])
    return types.TrainingRun(**fields)


def _register_gateway_tinker_routes(app: FastAPI, self_fn: Callable[[], GatewayServer]) -> None:
    """Register all /* Tinker routes on the given FastAPI app.

    self_fn is a zero-argument callable that returns the current GatewayServer
    replica instance (e.g. ``lambda: serve.get_replica_context().servable_object``).
    It is wired in via ``Depends`` so it is resolved lazily at request time.
    """

    @app.get('/healthz')
    async def healthz(request: Request) -> types.HealthResponse:
        return types.HealthResponse(status='ok')

    @app.get('/get_server_capabilities')
    async def get_server_capabilities(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> types.GetServerCapabilitiesResponse:
        # Convert twinkle.protocol.types.SupportedModel to tinker.types.SupportedModel
        tinker_supported_models = [types.SupportedModel(model_name=m.model_name) for m in self.training_models]
        return types.GetServerCapabilitiesResponse(supported_models=tinker_supported_models)

    @app.post('/telemetry')
    async def telemetry(request: Request, body: types.TelemetrySendRequest) -> types.TelemetryResponse:
        return types.TelemetryResponse(status='accepted')

    @app.post('/create_session')
    async def create_session(
            request: Request,
            body: types.CreateSessionRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> types.CreateSessionResponse:
        session_id = await self.state.create_session(body.model_dump())
        return types.CreateSessionResponse(session_id=session_id)

    @app.post('/session_heartbeat')
    async def session_heartbeat(
        request: Request, body: types.SessionHeartbeatRequest, self: GatewayServer = Depends(self_fn)
    ) -> types.SessionHeartbeatResponse:
        alive = await self.state.touch_session(body.session_id)
        if not alive:
            raise HTTPException(status_code=404, detail='Unknown session')
        return types.SessionHeartbeatResponse()

    @app.post('/create_sampling_session')
    async def create_sampling_session(
        request: Request, body: types.CreateSamplingSessionRequest, self: GatewayServer = Depends(self_fn)
    ) -> types.CreateSamplingSessionResponse:
        sampling_session_id = await self.state.create_sampling_session(body.model_dump())
        return types.CreateSamplingSessionResponse(sampling_session_id=sampling_session_id)

    @app.post('/retrieve_future')
    async def retrieve_future(request: Request,
                              body: types.FutureRetrieveRequest,
                              self: GatewayServer = Depends(self_fn)) -> Any:
        """Retrieve the result of an async task with long polling."""
        request_id = body.request_id
        outcome = await poll_future(self.state, request_id, owner_token=get_token_from_request(request))
        record = outcome.record
        request.state.task_id = request_id
        if outcome.timed_out:
            response_data: dict[str, Any] = {'type': 'try_again'}
            if record is not None:
                if queue_state := record.get('queue_state'):
                    response_data['queue_state'] = queue_state
                if queue_state_reason := record.get('queue_state_reason'):
                    response_data['queue_state_reason'] = queue_state_reason
            return response_data

        status = record.get('status')
        if status == 'failed':
            return _tinker_error_from_failure(record.get('failure'), request_id=request_id)

        result = record.get('result')
        if result is None:
            raise HTTPException(status_code=500, detail='Task completed but no result found')
        if hasattr(result, 'model_dump'):
            return result.model_dump()
        return result

    # --- Training Runs Endpoints ---

    @app.get('/training_runs')
    async def get_training_runs(request: Request, limit: int = 20, offset: int = 0) -> types.TrainingRunsResponse:
        token = get_token_from_request(request)
        response = TrainingRunManager(token).list_runs(limit=limit, offset=offset)
        return types.TrainingRunsResponse(
            training_runs=[_tinker_training_run(run) for run in response.training_runs],
            cursor=types.Cursor(**response.cursor.model_dump()))

    @app.get('/training_runs/{run_id}')
    async def get_training_run(request: Request, run_id: str) -> types.TrainingRun:
        token = get_token_from_request(request)
        run = TrainingRunManager(token).get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found')
        return _tinker_training_run(run)

    @app.get('/training_runs/{run_id}/checkpoints')
    async def get_run_checkpoints(request: Request, run_id: str) -> types.CheckpointsListResponse:
        token = get_token_from_request(request)
        response = create_checkpoint_manager(token).list_checkpoints(run_id)
        if not response:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found')
        return types.CheckpointsListResponse(
            checkpoints=[_tinker_checkpoint(checkpoint.model_dump()) for checkpoint in response.checkpoints],
            cursor=None)

    @app.delete('/training_runs/{run_id}/checkpoints/{checkpoint_id:path}')
    async def delete_run_checkpoint(request: Request, run_id: str, checkpoint_id: str) -> Any:
        token = get_token_from_request(request)
        success = await asyncio.to_thread(delete_checkpoint, token, run_id, checkpoint_id)
        if not success:
            raise HTTPException(status_code=404, detail=f'Checkpoint {checkpoint_id} not found for run {run_id}')
        return None

    @app.post('/weights_info')
    async def weights_info(request: Request, body: dict[str, Any]) -> types.WeightsInfoResponse:
        token = get_token_from_request(request)
        tinker_path = body.get('tinker_path')
        response = create_checkpoint_manager(token).get_weights_info(tinker_path)
        if not response:
            raise HTTPException(status_code=404, detail=f'Weights at {tinker_path} not found')
        return types.WeightsInfoResponse(**response)

    @app.post('/training_runs/{run_id}/checkpoints/{checkpoint_id:path}/publish')
    async def publish_checkpoint(request: Request,
                                 run_id: str,
                                 checkpoint_id: str,
                                 self: GatewayServer = Depends(self_fn)) -> Response:
        token = get_token_from_request(request)

        training_run_manager = TrainingRunManager(token)
        checkpoint_manager = create_checkpoint_manager(token)

        run = training_run_manager.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found or access denied')

        checkpoint = checkpoint_manager.get(run_id, checkpoint_id)
        if not checkpoint:
            raise HTTPException(status_code=404, detail=f'Checkpoint {checkpoint_id} not found')

        async with self._modelscope_config_lock:
            try:
                from modelscope.hub.api import HubApi, ModelScopeConfig
                hub_api = HubApi(token=token)
                hub_api.login()
                username = ModelScopeConfig.get_user_info()[0]
            except Exception as e:
                logger.error('Failed to get username from ModelScope (%s)', type(e).__name__)
                raise HTTPException(
                    status_code=401,
                    detail='Failed to get username from ModelScope. Please ensure your token is valid.')

        checkpoint_name = checkpoint_id.split('/')[-1]
        hub_model_id = f'{username}/{run_id}_{checkpoint_name}'
        def publish():
            with checkpoint_manager.hold_upload_dir(checkpoint.twinkle_path) as folder:
                HubOperation.push_to_hub(repo_id=hub_model_id, folder_path=folder, token=token, private=True)

        await asyncio.to_thread(publish)
        checkpoint_manager.record_hub_upload(run_id, hub_model_id, None)

        return Response(status_code=204)

    # --- Model Proxy Endpoints ---

    @app.post('/create_model')
    async def create_model(request: Request, body: types.CreateModelRequest,
                           self: GatewayServer = Depends(self_fn)) -> Any:
        self._validate_base_model(body.base_model)
        return await self.proxy.proxy_to_model(request, 'create_model', body.base_model)

    @app.post('/get_info')
    async def get_info(request: Request, body: types.GetInfoRequest, self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'get_info', await self._get_base_model(body.model_id))

    @app.post('/unload_model')
    async def unload_model(request: Request, body: types.UnloadModelRequest,
                           self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'unload_model', await self._get_base_model(body.model_id))

    @app.post('/forward')
    async def forward(request: Request, body: types.ForwardRequest, self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'forward', await self._get_base_model(body.model_id))

    @app.post('/forward_backward')
    async def forward_backward(request: Request,
                               body: types.ForwardBackwardRequest,
                               self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'forward_backward', await self._get_base_model(body.model_id))

    @app.post('/optim_step')
    async def optim_step(request: Request, body: types.OptimStepRequest, self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'optim_step', await self._get_base_model(body.model_id))

    @app.post('/save_weights')
    async def save_weights(request: Request, body: types.SaveWeightsRequest,
                           self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'save_weights', await self._get_base_model(body.model_id))

    @app.post('/load_weights')
    async def load_weights(request: Request, body: types.LoadWeightsRequest,
                           self: GatewayServer = Depends(self_fn)) -> Any:
        return await self.proxy.proxy_to_model(request, 'load_weights', await self._get_base_model(body.model_id))

    # --- Sampler Proxy Endpoints ---

    @app.post('/asample')
    async def asample(request: Request, body: types.SampleRequest, self: GatewayServer = Depends(self_fn)) -> Any:
        base_model, _ = await resolve_tinker_sampling_target(
            self.state,
            base_model=body.base_model,
            model_path=body.model_path,
            sampling_session_id=body.sampling_session_id,
        )
        if not base_model:
            raise HTTPException(status_code=400, detail='base_model is required but could not be resolved')
        return await self.proxy.proxy_to_sampler(request, 'asample', base_model)

    @app.post('/save_weights_for_sampler')
    async def save_weights_for_sampler(
            request: Request,
            body: types.SaveWeightsForSamplerRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> Any:
        return await self.proxy.proxy_to_model(request, 'save_weights_for_sampler', await
                                               self._get_base_model(body.model_id))

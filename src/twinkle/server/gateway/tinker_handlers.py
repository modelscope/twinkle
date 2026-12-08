# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Tinker-compatible gateway handlers.

All endpoints are prefixed /* and registered via _register_gateway_tinker_routes(app, self_fn).
self_fn is injected via FastAPI Depends to obtain the GatewayServer instance at request time.
"""
from __future__ import annotations

from collections.abc import Callable
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from tinker import types
from typing import TYPE_CHECKING, Annotated, Any

if TYPE_CHECKING:
    from .app import GatewayServer

from twinkle.hub import HubOperation
from twinkle.server.checkpoint import create_checkpoint_manager, create_training_run_manager
from twinkle.server.lifecycle.envelope import error_payload_from_failure
from twinkle.server.middleware.auth import get_token_from_request
from twinkle.utils.logger import get_logger
from .use_cases import delete_checkpoint
from .use_cases import get_training_run as get_training_run_use_case
from .use_cases import get_weights_info, list_checkpoints, list_training_runs, poll_future

logger = get_logger()


def _tinker_error_from_failure(stored: Any, *, request_id: str) -> dict[str, Any]:
    """Serialize the shared failure presentation with Tinker's field names."""
    return error_payload_from_failure(stored, request_id=request_id).model_dump(mode='json', exclude_none=True)


# Request-scoped GatewayServer dependency, rebound on every route registration.
# It must live in module globals: `from __future__ import annotations` turns the endpoint
# annotations into strings, and FastAPI resolves them against the endpoint function's
# __globals__. A function-local alias is invisible there and FastAPI silently degrades
# ``self`` into a required query parameter (422 at request time) instead of a dependency.
GatewayServerDep: Any


def _register_gateway_tinker_routes(app: FastAPI, self_fn: Callable[[], GatewayServer]) -> None:
    """Register all /* Tinker routes on the given FastAPI app.

    self_fn is a zero-argument callable that returns the current GatewayServer
    replica instance (e.g. ``lambda: serve.get_replica_context().servable_object``).
    It is wired in via ``Depends`` so it is resolved lazily at request time.
    """
    global GatewayServerDep
    GatewayServerDep = Annotated[Any, Depends(self_fn)]

    @app.get('/healthz')
    async def healthz(request: Request) -> types.HealthResponse:
        return types.HealthResponse(status='ok')

    @app.get('/get_server_capabilities')
    async def get_server_capabilities(
        request: Request,
        self: GatewayServerDep,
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
        self: GatewayServerDep,
    ) -> types.CreateSessionResponse:
        session_id = await self.state.create_session(body.model_dump())
        return types.CreateSessionResponse(session_id=session_id)

    @app.post('/session_heartbeat')
    async def session_heartbeat(request: Request, body: types.SessionHeartbeatRequest,
                                self: GatewayServerDep) -> types.SessionHeartbeatResponse:  # noqa: E125
        alive = await self.state.touch_session(body.session_id)
        if not alive:
            raise HTTPException(status_code=404, detail='Unknown session')
        return types.SessionHeartbeatResponse()

    @app.post('/create_sampling_session')
    async def create_sampling_session(request: Request, body: types.CreateSamplingSessionRequest,
                                      self: GatewayServerDep) -> types.CreateSamplingSessionResponse:  # noqa: E125
        sampling_session_id = await self.state.create_sampling_session(body.model_dump())
        return types.CreateSamplingSessionResponse(sampling_session_id=sampling_session_id)

    @app.post('/retrieve_future')
    async def retrieve_future(request: Request, body: types.FutureRetrieveRequest, self: GatewayServerDep) -> Any:
        """Retrieve the result of an async task with long polling."""
        request_id = body.request_id
        await self.state.assert_future_owner(request_id, get_token_from_request(request))
        outcome = await poll_future(self.state, request_id)
        record = outcome.record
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
        return list_training_runs(token, 'tinker', limit=limit, offset=offset)

    @app.get('/training_runs/{run_id}')
    async def get_training_run(request: Request, run_id: str) -> types.TrainingRun:
        token = get_token_from_request(request)
        run = get_training_run_use_case(token, 'tinker', run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found')
        return run

    @app.get('/training_runs/{run_id}/checkpoints')
    async def get_run_checkpoints(request: Request, run_id: str) -> types.CheckpointsListResponse:
        token = get_token_from_request(request)
        response = list_checkpoints(token, 'tinker', run_id)
        if not response:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found')
        return response

    @app.delete('/training_runs/{run_id}/checkpoints/{checkpoint_id:path}')
    async def delete_run_checkpoint(request: Request, run_id: str, checkpoint_id: str) -> Any:
        token = get_token_from_request(request)
        success = delete_checkpoint(token, 'tinker', run_id, checkpoint_id)
        if not success:
            raise HTTPException(status_code=404, detail=f'Checkpoint {checkpoint_id} not found for run {run_id}')
        return None

    @app.post('/weights_info')
    async def weights_info(request: Request, body: dict[str, Any]) -> types.WeightsInfoResponse:
        token = get_token_from_request(request)
        tinker_path = body.get('tinker_path')
        response = get_weights_info(token, 'tinker', tinker_path)
        if not response:
            raise HTTPException(status_code=404, detail=f'Weights at {tinker_path} not found')
        return response

    @app.post('/training_runs/{run_id}/checkpoints/{checkpoint_id:path}/publish')
    async def publish_checkpoint(request: Request, run_id: str, checkpoint_id: str, self: GatewayServerDep) -> Response:
        token = get_token_from_request(request)

        training_run_manager = create_training_run_manager(token, client_type='tinker')
        checkpoint_manager = create_checkpoint_manager(token, client_type='tinker')

        run = training_run_manager.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f'Training run {run_id} not found or access denied')

        checkpoint = checkpoint_manager.get(run_id, checkpoint_id)
        if not checkpoint:
            raise HTTPException(status_code=404, detail=f'Checkpoint {checkpoint_id} not found')

        checkpoint_dir = str(checkpoint_manager.get_ckpt_dir(run_id, checkpoint_id))

        async with self._modelscope_config_lock:
            try:
                from modelscope.hub.api import HubApi, ModelScopeConfig
                hub_api = HubApi(token=token)
                hub_api.login()
                username = ModelScopeConfig.get_user_info()[0]
            except Exception as e:
                logger.error(f'Failed to get username from ModelScope: {e}')
                raise HTTPException(
                    status_code=401,
                    detail='Failed to get username from ModelScope. Please ensure your token is valid.')

        checkpoint_name = checkpoint_id.split('/')[-1]
        hub_model_id = f'{username}/{run_id}_{checkpoint_name}'
        HubOperation.push_to_hub(repo_id=hub_model_id, folder_path=checkpoint_dir, token=token, private=True)

        return Response(status_code=204)

    # --- Model Proxy Endpoints ---

    @app.post('/create_model')
    async def create_model(request: Request, body: types.CreateModelRequest, self: GatewayServerDep) -> Any:
        self._validate_base_model(body.base_model)
        return await self.proxy.proxy_to_model(request, 'create_model', body.base_model)

    @app.post('/get_info')
    async def get_info(request: Request, body: types.GetInfoRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'get_info', await self._get_base_model(body.model_id))

    @app.post('/unload_model')
    async def unload_model(request: Request, body: types.UnloadModelRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'unload_model', await self._get_base_model(body.model_id))

    @app.post('/forward')
    async def forward(request: Request, body: types.ForwardRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'forward', await self._get_base_model(body.model_id))

    @app.post('/forward_backward')
    async def forward_backward(request: Request, body: types.ForwardBackwardRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'forward_backward', await self._get_base_model(body.model_id))

    @app.post('/optim_step')
    async def optim_step(request: Request, body: types.OptimStepRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'optim_step', await self._get_base_model(body.model_id))

    @app.post('/save_weights')
    async def save_weights(request: Request, body: types.SaveWeightsRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'save_weights', await self._get_base_model(body.model_id))

    @app.post('/load_weights')
    async def load_weights(request: Request, body: types.LoadWeightsRequest, self: GatewayServerDep) -> Any:
        return await self.proxy.proxy_to_model(request, 'load_weights', await self._get_base_model(body.model_id))

    # --- Sampler Proxy Endpoints ---

    @app.post('/asample')
    async def asample(request: Request, body: types.SampleRequest, self: GatewayServerDep) -> Any:
        base_model = body.base_model
        if not base_model and body.sampling_session_id:
            session = await self.state.get_sampling_session(body.sampling_session_id)
            if session:
                base_model = session.get('base_model')
        if not base_model:
            raise HTTPException(status_code=400, detail='base_model is required but could not be resolved')
        return await self.proxy.proxy_to_sampler(request, 'asample', base_model)

    @app.post('/save_weights_for_sampler')
    async def save_weights_for_sampler(
        request: Request,
        body: types.SaveWeightsForSamplerRequest,
        self: GatewayServerDep,
    ) -> Any:
        return await self.proxy.proxy_to_model(request, 'save_weights_for_sampler', await
                                               self._get_base_model(body.model_id))

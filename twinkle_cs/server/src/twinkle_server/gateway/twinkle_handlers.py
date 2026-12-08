# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
import asyncio

from collections.abc import Callable
from fastapi import Depends, FastAPI, Request
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import GatewayServer

import twinkle.protocol.types as types
from twinkle_server.checkpoint import create_checkpoint_manager, TrainingRunManager, validate_user_path
from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError
from twinkle_server.lifecycle.envelope import envelope_from_record
from twinkle_server.lifecycle.poll_config import long_poll_window
from twinkle_server.middleware.auth import get_token_from_request, verify_admin_token
from twinkle.utils.logger import get_logger
from .use_cases import delete_checkpoint, poll_future

logger = get_logger()


def _register_gateway_twinkle_routes(app: FastAPI, self_fn: Callable[[], GatewayServer]) -> None:
    """Register all /twinkle/* routes on the given FastAPI app."""

    @app.get('/twinkle/capacity_info', response_model=types.CapacityInfoResponse)
    async def get_capacity_info(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> types.CapacityInfoResponse:
        info = await self.state.get_capacity_info()
        return types.CapacityInfoResponse(**info)

    def require_admin_token(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> None:
        verify_admin_token(request, getattr(self, 'admin_token', None))

    @app.get(
        '/twinkle/admin/lora_usage',
        response_model=types.LoraUsageResponse,
        dependencies=[Depends(require_admin_token)],
    )
    async def get_admin_lora_usage(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> types.LoraUsageResponse:
        """Return a point-in-time LoRA occupancy snapshot keyed by tenant fingerprint.

        Advisory read: callers that need reservation guarantees must serialize their
        own admission loop rather than relying on cross-request atomicity here.
        """
        return types.LoraUsageResponse(**await self.get_lora_usage())

    @app.get('/twinkle/healthz', response_model=types.HealthResponse)
    async def healthz(request: Request) -> types.HealthResponse:
        return types.HealthResponse(status='ok')

    @app.get('/twinkle/healthz/deep')
    async def healthz_deep(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> dict:
        """Deep health check: 503 if any model deployment's actors are unreachable;
        the entrypoint watchdog should poll this to detect silent failures."""
        from fastapi.responses import JSONResponse

        results = {}
        all_healthy = True

        for model in self.training_models:
            model_name = model.model_name
            try:
                resp = await self.proxy.proxy_request(request, 'healthz', model_name, 'model')
                healthy = (resp.status_code == 200)
                if healthy:
                    import json
                    healthy = json.loads(resp.body).get('healthy', True)
                if not healthy:
                    all_healthy = False
                results[model_name] = {
                    'healthy': healthy,
                    'status_code': resp.status_code,
                }
            except Exception as e:
                all_healthy = False
                results[model_name] = {
                    'healthy': False,
                    'detail': str(e),
                }

        body = {'healthy': all_healthy, 'models': results}
        if not all_healthy:
            return JSONResponse(status_code=503, content=body)
        return body

    @app.get('/twinkle/get_server_capabilities', response_model=types.GetServerCapabilitiesResponse)
    async def get_server_capabilities(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> types.GetServerCapabilitiesResponse:
        return types.GetServerCapabilitiesResponse(
            supported_models=self.training_models,
            protocol_version=1,
            features=types.ClientFeatures(
                task_envelope=True,
                cancel=True,
                data_plane=True,
                full_training=True,
                batch_retrieve=False,
            ),
            limits=types.ProtocolLimits(long_poll_timeout_seconds=long_poll_window()),
        )

    @app.post('/twinkle/create_session', response_model=types.CreateSessionResponse)
    async def create_session(
            request: Request,
            body: types.CreateSessionRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> types.CreateSessionResponse:
        session_id = await self.state.create_session(body.model_dump())
        return types.CreateSessionResponse(session_id=session_id)

    @app.post('/twinkle/session_heartbeat', response_model=types.SessionHeartbeatResponse)
    async def session_heartbeat(
            request: Request,
            body: types.SessionHeartbeatRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> types.SessionHeartbeatResponse:
        alive = await self.state.touch_session(body.session_id)
        if not alive:
            raise ResourceNotFoundError('Unknown session')
        return types.SessionHeartbeatResponse()

    @app.post('/twinkle/retrieve_future', response_model=types.TaskEnvelope)
    async def retrieve_future(
            request: Request,
            body: types.RetrieveFutureRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> types.TaskEnvelope:
        """Long-poll a twinkle-native task to a terminal state.

        200 for every outcome except a request_id invisible for a whole window;
        ``completed`` with a null result is a valid success (step / zero_grad /
        lr_step return None). Polling uses a fixed interval — exponential backoff
        measured ~22% slower per step (see ``poll_config``).
        """
        request_id = body.request_id
        outcome = await poll_future(
            self.state, request_id, after_progress=body.after_progress, owner_token=get_token_from_request(request))
        if outcome.record is None:
            raise ResourceNotFoundError(f'request_id {request_id} not found or expired')
        request.state.task_id = request_id
        return envelope_from_record(request_id, outcome.record)

    @app.post('/twinkle/cancel', response_model=types.CancelResponse)
    async def cancel_future(
            request: Request,
            body: types.CancelRequest,
            self: GatewayServer = Depends(self_fn),
    ) -> types.CancelResponse:
        """Best-effort cancel: drops a not-yet-started task from the compute queue;
        running or terminal tasks are reported but never interrupted."""
        await self.state.assert_future_owner(body.request_id, get_token_from_request(request))
        result = await self.state.cancel_future(body.request_id)
        return types.CancelResponse(**result)

    @app.get('/twinkle/training_runs', response_model=types.TrainingRunsResponse)
    async def get_training_runs(request: Request, limit: int = 20, offset: int = 0) -> types.TrainingRunsResponse:
        token = get_token_from_request(request)
        return TrainingRunManager(token).list_runs(limit=limit, offset=offset)

    @app.get('/twinkle/training_runs/{run_id}', response_model=types.TrainingRun)
    async def get_training_run(request: Request, run_id: str) -> types.TrainingRun:
        token = get_token_from_request(request)
        run = TrainingRunManager(token).get_with_permission(run_id)
        if not run:
            raise ResourceNotFoundError(f'Training run {run_id} not found or access denied')
        return run

    @app.get('/twinkle/training_runs/{run_id}/checkpoints', response_model=types.CheckpointsListResponse)
    async def get_run_checkpoints(request: Request, run_id: str) -> types.CheckpointsListResponse:
        token = get_token_from_request(request)
        response = create_checkpoint_manager(token).list_checkpoints(run_id)
        if response is None:
            raise ResourceNotFoundError(f'Training run {run_id} not found or access denied')
        return response

    @app.delete(
        '/twinkle/training_runs/{run_id}/checkpoints/{checkpoint_id:path}',
        response_model=types.DeleteCheckpointResponse)
    async def delete_run_checkpoint(request: Request, run_id: str, checkpoint_id: str,
                                    missing_ok: bool = False) -> types.DeleteCheckpointResponse:
        """Delete a checkpoint, accepting an absent path only for an authorized training run."""
        token = get_token_from_request(request)

        if not validate_user_path(token, checkpoint_id):
            raise RequestRejectedError('Invalid checkpoint path: path traversal not allowed')

        success = await asyncio.to_thread(
            delete_checkpoint, token, run_id, checkpoint_id, missing_ok=missing_ok)
        if not success:
            raise ResourceNotFoundError(f'Checkpoint {checkpoint_id} not found or access denied')

        return types.DeleteCheckpointResponse(success=True, message=f'Checkpoint {checkpoint_id} is absent')

    @app.post('/twinkle/weights_info', response_model=types.WeightsInfoResponse)
    async def weights_info(request: Request, body: types.WeightsInfoRequest) -> types.WeightsInfoResponse:
        token = get_token_from_request(request)
        response = create_checkpoint_manager(token).get_weights_info(body.twinkle_path)
        if response is None:
            raise ResourceNotFoundError(f'Weights at {body.twinkle_path} not found or access denied')
        return types.WeightsInfoResponse(
            training_run_id=response.get('training_run_id', ''),
            base_model=response['base_model'],
            model_owner=response.get('model_owner', ''),
            is_lora=response.get('is_lora', False),
            lora_rank=response.get('lora_rank'))

    @app.get('/twinkle/checkpoint_path/{run_id}/{checkpoint_id:path}', response_model=types.CheckpointPathResponse)
    async def get_checkpoint_path(request: Request, run_id: str, checkpoint_id: str) -> types.CheckpointPathResponse:
        token = get_token_from_request(request)

        if not validate_user_path(token, checkpoint_id):
            raise RequestRejectedError('Invalid checkpoint path: path traversal not allowed')

        training_run_manager = TrainingRunManager(token)
        checkpoint_manager = create_checkpoint_manager(token)

        run = training_run_manager.get(run_id)
        if not run:
            raise ResourceNotFoundError(f'Training run {run_id} not found or access denied')

        checkpoint = checkpoint_manager.get(run_id, checkpoint_id)
        if not checkpoint:
            raise ResourceNotFoundError(f'Checkpoint {checkpoint_id} not found')

        ckpt_dir = checkpoint_manager.get_ckpt_dir(run_id, checkpoint_id)
        return types.CheckpointPathResponse(path=str(ckpt_dir), twinkle_path=checkpoint.twinkle_path)

    @app.get('/twinkle/status')
    async def status(
            request: Request,
            self: GatewayServer = Depends(self_fn),
    ) -> dict:
        cleanup_stats = await self.state.get_cleanup_stats()
        return {
            'resources': cleanup_stats['resource_counts'],
            'cleanup': {
                'running': cleanup_stats['cleanup_running'],
                'expiration_timeout': cleanup_stats['expiration_timeout'],
            },
        }

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Stable CPU ingress for an owned sampling pool; existing sampler wire is forwarded intact."""

from __future__ import annotations
import asyncio

import json
from fastapi import Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.deployment import bind_deployment, build_deployment_app
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.lifecycle.envelope import envelope_from_record
from twinkle_server.lifecycle.proxy import ForwardedRequest
from twinkle_server.lifecycle.sampling_target import resolve_tinker_sampling_target
from twinkle_server.middleware.auth import get_token_from_request, install_api_key_gate
from twinkle_server.sampler.submission import existing_sample, sample_submission
from twinkle_server.sampler.weights import is_full_checkpoint
from twinkle_server.state import get_server_state
from twinkle_server.telemetry.tracing import inject_context, record_http_status, traced_operation
from .controller import sampler_controller_name


class SamplerRouter:
    # __init__ must stay synchronous: Ray Serve's FastAPI ingress wrapper calls the user
    # constructor synchronously (ASGIIngressWrapper in ray/serve/api.py) -- an async
    # __init__'s coroutine is never awaited, so none of its body runs and forwarding dies
    # on a missing attribute. Both operations here are plain sync calls anyway.
    def __init__(self, namespace, pool_id, model_id):
        import ray

        self.state = get_server_state()
        self.model_id = model_id
        self.controller = ray.get_actor(sampler_controller_name(namespace, pool_id), namespace=namespace)

    async def forward(self, request, endpoint):
        request.state.base_model = self.model_id
        body = await request.body()
        payload: ForwardedRequest = {
            "endpoint": endpoint,
            "body": body,
            "method": request.method,
            "headers": list(request.headers.raw),
            "query_string": request.scope.get("query_string", b""),
        }
        full_path = None
        submission = None
        if endpoint in ("twinkle/sample", "twinkle/sample_stream", "twinkle/sample_to_data_plane", "tinker/asample"):
            try:
                data = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            path = data.get("adapter_uri")
            if endpoint == "tinker/asample":
                base_model, path = await resolve_tinker_sampling_target(
                    self.state,
                    base_model=data.get("base_model"),
                    model_path=data.get("model_path"),
                    sampling_session_id=data.get("sampling_session_id"),
                )
                if base_model and base_model != self.model_id:
                    raise RequestRejectedError("Requested base model does not match this sampler.")
            if endpoint in ("twinkle/sample", "tinker/asample"):
                try:
                    submission = sample_submission(request, endpoint, self.model_id, data)
                except ValidationError:
                    # The replica owns wire validation and its error response.
                    pass
                if submission is not None:
                    record = await existing_sample(self.state, submission, get_token_from_request(request))
                    if record is not None:
                        request.state.task_id = submission.request_id
                        if endpoint == "twinkle/sample":
                            envelope = envelope_from_record(submission.request_id, record)
                            return JSONResponse(envelope.model_dump(mode="json"))
                        return JSONResponse({"request_id": submission.request_id, "model_id": None})
            # The existing handler remains responsible for its validation/wire errors.
            if path:
                client_type = "tinker" if endpoint.startswith("tinker/") else "twinkle"
                _, resolved = create_checkpoint_manager(
                    get_token_from_request(request), client_type=client_type
                ).parse_adapter_uri(path)
                if await asyncio.to_thread(is_full_checkpoint, resolved):
                    full_path = resolved
        stream = endpoint == "twinkle/sample_stream"
        queue = None
        if stream:
            from ray.util.queue import Queue

            queue = Queue(maxsize=128)
        try:
            with traced_operation("sampler.forward", attrs={"twinkle.transport": "ray"}) as span:
                carrier = {}
                inject_context(carrier)
                trace_headers = {key.encode(): value.encode() for key, value in carrier.items()}
                payload["headers"] = [
                    (key, value) for key, value in payload["headers"] if key.lower() not in trace_headers
                ] + list(trace_headers.items())
                options = {"submission": submission} if submission is not None else {}
                reply = await self.controller.request.remote(payload, queue, full_path, **options)
                record_http_status(span, reply["status"], client=True)
        except BaseException:
            if queue is not None:
                queue.shutdown(force=True)
            raise
        headers = {
            key.decode(): value.decode()
            for key, value in reply["headers"]
            if key.lower() not in (b"content-length", b"transfer-encoding")
        }
        request.state.forwarded_429 = reply["status"] == 429
        if not stream:
            return Response(reply["body"], status_code=reply["status"], headers=headers)

        async def generate():
            try:
                while True:
                    item = await queue.get_async()
                    if item is None:
                        return
                    yield item
            finally:
                queue.shutdown(force=True)

        return StreamingResponse(generate(), status_code=reply["status"], headers=headers)


def build_sampler_router(namespace, pool_id, deploy_options, *, model_id, api_key=None):
    def routes(app, get_self):
        @app.get("/healthz")
        async def health(self=Depends(get_self)):
            diagnostic = await self.controller.diagnostics.remote()
            return {"healthy": diagnostic["ready"], **diagnostic}

        @app.post("/twinkle/{endpoint}")
        async def native(request: Request, endpoint: str, self=Depends(get_self)):
            return await self.forward(request, f"twinkle/{endpoint}")

        @app.post("/tinker/{endpoint}")
        async def tinker(request: Request, endpoint: str, self=Depends(get_self)):
            return await self.forward(request, f"tinker/{endpoint}")

    app = build_deployment_app("SamplerRouter", routes)
    # The router is the sampler's PUBLIC ingress on the same proxy port as the gateway: without
    # this gate a caller could skip the gateway's api_key check and generate anonymously by
    # hitting {route_prefix}/sampler/{model}/twinkle/sample directly (the identity middleware's
    # is_token_valid hook accepts every token). The gateway forwards the caller's Bearer key, so
    # legitimate proxied traffic passes unchanged.
    install_api_key_gate(app, api_key)
    return bind_deployment(
        app, SamplerRouter, deploy_options, deployment_name="SamplerRouter", bind_args=(namespace, pool_id, model_id)
    )

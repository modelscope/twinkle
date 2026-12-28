# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import json
from fastapi import Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from twinkle_server.config.application_spec import SamplerArgs
from twinkle_server.deployment import bind_deployment, build_deployment_app
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.lifecycle.envelope import envelope_from_record
from twinkle_server.lifecycle.proxy import ForwardedRequest
from twinkle_server.lifecycle.sampling_target import resolve_tinker_sampling_target
from twinkle_server.middleware.auth import get_token_from_request, install_api_key_gate
from twinkle_server.sampler.submission import existing_sample, sample_submission
from twinkle_server.sampler.template import sampler_template_config
from twinkle_server.state import get_server_state
from twinkle_server.telemetry.tracing import inject_context, record_http_status, traced_operation

from twinkle.protocol.types.sampler import SamplerSetTemplateRequest, SamplerSetTemplateResponse
from .controller import sampler_controller_name


class SamplerRouter:
    # __init__ must stay synchronous: Serve's ASGI ingress calls it synchronously, so an
    # async __init__'s coroutine is never awaited and none of its body runs.
    def __init__(self, namespace, pool_id, model_id):
        import ray

        self.state = get_server_state()
        self.model_id = model_id
        self.controller = ray.get_actor(sampler_controller_name(namespace, pool_id), namespace=namespace)

    async def forward(self, request, endpoint):
        request.state.base_model = self.model_id
        body = await request.body()
        payload: ForwardedRequest = {
            'endpoint': endpoint,
            'body': body,
            'method': request.method,
            'headers': list(request.headers.raw),
            'query_string': request.scope.get('query_string', b''),
        }
        checkpoint = None
        submission = None
        if endpoint in ('twinkle/sample', 'twinkle/sample_stream', 'twinkle/sample_to_data_plane', 'tinker/asample'):
            try:
                data = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            path = data.get('adapter_uri')
            if endpoint == 'tinker/asample':
                base_model, path = await resolve_tinker_sampling_target(
                    self.state,
                    base_model=data.get('base_model'),
                    model_path=data.get('model_path'),
                    sampling_session_id=data.get('sampling_session_id'),
                )
                if base_model and base_model != self.model_id:
                    raise RequestRejectedError('Requested base model does not match this sampler.')
            if endpoint in ('twinkle/sample', 'tinker/asample'):
                try:
                    submission = sample_submission(request, endpoint, self.model_id, data)
                except ValidationError:
                    # The replica owns wire validation and its error response.
                    pass
                if submission is not None:
                    record = await existing_sample(self.state, submission, get_token_from_request(request))
                    if record is not None:
                        request.state.task_id = submission.request_id
                        if endpoint == 'twinkle/sample':
                            envelope = envelope_from_record(submission.request_id, record)
                            return JSONResponse(envelope.model_dump(mode='json'))
                        return JSONResponse({'request_id': submission.request_id, 'model_id': None})
            if isinstance(path, str) and path:
                checkpoint = (get_token_from_request(request), path)
        stream = endpoint == 'twinkle/sample_stream'
        queue = None
        if stream:
            from ray.util.queue import Queue

            queue = Queue(maxsize=128)
        try:
            with traced_operation('sampler.forward', attrs={'twinkle.transport': 'ray'}) as span:
                carrier = {}
                inject_context(carrier)
                trace_headers = {key.encode(): value.encode() for key, value in carrier.items()}
                payload['headers'] = [
                    (key, value) for key, value in payload['headers'] if key.lower() not in trace_headers
                ] + list(trace_headers.items())
                options = {'submission': submission} if submission is not None else {}
                if submission is not None and endpoint == 'tinker/asample':
                    options['owner_token'] = get_token_from_request(request)
                if checkpoint is not None:
                    options['checkpoint'] = checkpoint
                reply = await self.controller.request.remote(payload, queue, **options)
                record_http_status(span, reply['status'], client=True)
        except BaseException:
            if queue is not None:
                queue.shutdown(force=True)
            raise
        headers = {
            key.decode(): value.decode()
            for key, value in reply['headers'] if key.lower() not in (b'content-length', b'transfer-encoding')
        }
        request.state.forwarded_429 = reply['status'] == 429
        if not stream:
            return Response(reply['body'], status_code=reply['status'], headers=headers)

        async def generate():
            try:
                while True:
                    item = await queue.get_async()
                    if item is None:
                        return
                    yield item
            finally:
                queue.shutdown(force=True)

        return StreamingResponse(generate(), status_code=reply['status'], headers=headers)


def _check_template_request(body: SamplerSetTemplateRequest, args: SamplerArgs, model_id: str) -> None:
    if body.adapter_name:
        raise RequestRejectedError('Shared sampler templates cannot be changed per adapter')

    if body.template_cls == 'SwiftTemplate' and args.sampler_type in ('vllm', 'vllm_async', 'sglang', 'sglang_async'):
        # Swift sends token IDs encoded by its own template; the client face and Sampler.set_template
        # are engine-agnostic, so a served sglang engine takes the same spec as a served vLLM one.
        # Validate the full spec schema, not just the model id: widening the engine allowlist must not
        # admit under-validated specs (a model_info dict and a string model id for the deployed model,
        # the same schema the model application's _bind_swift_template_spec enforces).
        spec = body.init_kwargs.get('template_spec')
        model = spec.get('model') if isinstance(spec, dict) else None
        info = spec.get('model_info') if isinstance(spec, dict) else None
        model_id_or_dir = model.get('model_id_or_dir') if isinstance(model, dict) else None
        if (set(body.init_kwargs) == {'template_spec'} and isinstance(info, dict)
                and isinstance(model_id_or_dir, str) and model_id_or_dir in (model_id, args.model_id)):
            return
        raise RequestRejectedError('Swift sampling requires a template spec for the deployed model')

    configured = sampler_template_config(args.model_id, args.sampler_type, args.template, args.engine_args)
    template_cls = configured.pop('template_cls')
    configured.setdefault('model_id', args.model_id)
    requested = body.init_kwargs
    if requested.get('model_id') == model_id:
        requested = {**requested, 'model_id': args.model_id}
    if body.template_cls != template_cls or any(key not in configured or configured[key] != value
                                                for key, value in requested.items()):
        raise RequestRejectedError('Shared sampler uses its deployment template')


def build_sampler_router(namespace, pool_id, deploy_options, *, model_id, args: SamplerArgs):

    def routes(app, get_self):

        @app.get('/healthz')
        async def health(self=Depends(get_self)):
            diagnostic = await self.controller.diagnostics.remote()
            return {'healthy': diagnostic['ready'], **diagnostic}

        @app.post('/twinkle/set_template', response_model=SamplerSetTemplateResponse)
        async def set_template(body: SamplerSetTemplateRequest):
            _check_template_request(body, args, model_id)
            return SamplerSetTemplateResponse()

        @app.post('/twinkle/{endpoint}')
        async def native(request: Request, endpoint: str, self=Depends(get_self)):
            return await self.forward(request, f'twinkle/{endpoint}')

        @app.post('/tinker/{endpoint}')
        async def tinker(request: Request, endpoint: str, self=Depends(get_self)):
            return await self.forward(request, f'tinker/{endpoint}')

    app = build_deployment_app('SamplerRouter', routes)
    # Public ingress on the gateway's proxy port: without this gate callers could bypass
    # the gateway api_key check; the gateway forwards the caller's Bearer key unchanged.
    install_api_key_gate(app, args.api_key)
    return bind_deployment(
        app, SamplerRouter, deploy_options, deployment_name='SamplerRouter', bind_args=(namespace, pool_id, model_id))

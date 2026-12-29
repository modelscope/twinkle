# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared deployment construction. Middleware ordering is load-bearing: FastAPI runs
``http`` middleware LIFO, so the LAST registered is the OUTERMOST."""
from __future__ import annotations

import logging
import traceback
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from ray import serve
from ray.exceptions import RayActorError, RayTaskError
from twinkle_server.exceptions import (RateLimitExceededError, ResourceExhaustedError, ResourceQuotaExceededError,
                                       TwinkleServerError)
from twinkle_server.middleware.auth import verify_request_token
from twinkle_server.resources.allocation import CapacityUnavailableError
from twinkle_server.task_errors import build_error_payload
from twinkle_server.telemetry.admission import record_admission_rejection
from twinkle_server.telemetry.http_middleware import create_metrics_middleware
from twinkle_server.telemetry.tracing import create_tracing_middleware
from typing import Any

from twinkle.protocol.types.errors import ErrorCategory

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))

# Type aliases for the per-builder customization points.
RegisterRoutes = Callable[[FastAPI, Callable[[], Any]], None]
OnShutdown = Callable[[Any], Awaitable[None]]


async def twinkle_server_error_handler(request: Request, exc: TwinkleServerError) -> JSONResponse:
    """Map a TwinkleServerError to a top-level ``ErrorPayload`` body (not nested
    under ``detail``) with the exception's ``error_code`` as status; user-category
    rejections carry no traceback."""
    request_id = getattr(request.state, 'request_id', None) or ''
    if isinstance(exc, RateLimitExceededError):
        reason = 'rate_limit'
    elif isinstance(exc, ResourceQuotaExceededError):
        reason = 'quota'
    elif isinstance(exc, (CapacityUnavailableError, ResourceExhaustedError)):
        reason = 'capacity'
    else:
        reason = None
    if reason is not None:
        record_admission_rejection(
            reason,
            deployment=getattr(request.state, 'metrics_deployment', 'unknown'),
            fingerprint=getattr(request.state, 'tenant_fingerprint', None),
            base_model=getattr(request.state, 'base_model', None),
        )
    payload = build_error_payload(
        str(exc) or exc.__class__.__name__,
        category=exc.category,
        error_code=exc.error_code,
        request_id=request_id,
    )
    return JSONResponse(status_code=exc.error_code, content=payload.model_dump(mode='json', exclude_none=True))


def _unhandled_error_summary(exc: Exception) -> str:
    # Ray puts the actionable part below the first line, which is all the payload keeps.
    if isinstance(exc, RayTaskError) and isinstance(exc.cause, BaseException):
        return f'{type(exc.cause).__name__}: {exc.cause}'
    if isinstance(exc, RayActorError):
        return ' '.join(line.strip() for line in str(exc).splitlines() if line.strip())
    return str(exc) or exc.__class__.__name__


# A body can produce hundreds of errors (one per element of a mis-typed tensor), and a
# response listing all of them helps nobody while costing bandwidth on every retry.
_MAX_VALIDATION_DETAILS = 20


def _validation_detail(error: dict[str, Any]) -> dict[str, Any]:
    """One pydantic error as a JSON-safe detail entry."""
    location = [str(part) for part in error.get('loc', ())]
    return {
        'field': location[-1] if location else '',
        'path': '.'.join(location),
        'type': error.get('type', ''),
        'message': error.get('msg', ''),
    }


def _validation_summary(errors: list[dict[str, Any]]) -> str:
    fields = []
    for error in errors:
        path = '.'.join(str(part) for part in error.get('loc', ()))
        if path and path not in fields:
            fields.append(path)
    shown = ', '.join(fields[:_MAX_VALIDATION_DETAILS]) or 'request body'
    suffix = '' if len(fields) <= _MAX_VALIDATION_DETAILS else f' (+{len(fields) - _MAX_VALIDATION_DETAILS} more)'
    return f'Request body validation failed for: {shown}{suffix}'


def _validation_mentions_unknown_field(errors: list[dict[str, Any]]) -> bool:
    return any(error.get('type') == 'extra_forbidden' for error in errors)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Map a body validation failure to a 422 carrying an ``ErrorPayload`` (the
    same wire shape as every other failure); per-field details, no traceback."""
    errors = list(exc.errors())
    message = _validation_summary(errors)
    if _validation_mentions_unknown_field(errors):
        # An unknown top-level field is what an older client looks like against a newer
        # server, so say so instead of leaving the caller to infer it from a field list.
        message += ('. Unknown fields are rejected; if this worked before, upgrade '
                    'twinkle-kit on the client to match the server version.')
    payload = build_error_payload(
        message,
        category=ErrorCategory.User,
        error_code=422,
        request_id=getattr(request.state, 'request_id', None) or '',
        details=[_validation_detail(error) for error in errors[:_MAX_VALIDATION_DETAILS]],
    )
    return JSONResponse(status_code=422, content=payload.model_dump(mode='json', exclude_none=True))


def get_servable() -> Any:
    """Servable-object accessor; ``None`` during lifespan startup (Ray Serve binds
    ``servable_object`` after startup), the live instance while serving requests."""
    return serve.get_replica_context().servable_object


def build_deployment_app(
    component: str,
    register_routes: RegisterRoutes,
    *,
    fastapi_kwargs: dict[str, Any] | None = None,
    on_shutdown: OnShutdown | None = None,
    attach_cleanup_middleware: bool = False,
    attach_replica_id_header: bool = False,
) -> FastAPI:
    """Build the FastAPI app with the canonical lifespan, error handlers,
    middleware stack and routes.

    Middleware registration order is load-bearing (FastAPI runs them LIFO):
    cleanup (innermost) → exception boundary → verify_token → tracing → metrics
    → optional replica-id header (outermost).

    Args:
        component: Tracing/metrics component label.
        register_routes: Registers routes given ``(app, get_servable)``.
        fastapi_kwargs: Extra kwargs forwarded to ``FastAPI(...)``.
        on_shutdown: Async teardown given the servable instance, run at lifespan shutdown.
        attach_cleanup_middleware: Gateway-only lazy-cleanup middleware.
        attach_replica_id_header: Add ``X-Twinkle-Replica-Id`` to every response.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Initialize telemetry in the worker process (after deserialization).
        from twinkle_server.telemetry.worker_init import ensure_telemetry_initialized
        ensure_telemetry_initialized()
        # start_cleanup_task() cannot run here: Ray Serve binds servable_object after
        # lifespan startup; it is lazy-started from the first request (LazyCleanupMixin).
        yield
        if on_shutdown is not None:
            try:
                await on_shutdown(get_servable())
            except Exception:
                pass
        # Flush buffered OTLP batches on graceful replica termination.
        import asyncio
        from twinkle_server.telemetry import shutdown_telemetry_safely
        await asyncio.to_thread(shutdown_telemetry_safely)

    app = FastAPI(lifespan=lifespan, **(fastapi_kwargs or {}))

    app.add_exception_handler(TwinkleServerError, twinkle_server_error_handler)
    # Registered here so validation failures answer with the same ErrorPayload
    # shape on every deployment.
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    # FastAPI runs middleware LIFO: last registered is outermost. Register cleanup
    # first (innermost), then exception boundary, auth, tracing, metrics, replica-id.
    if attach_cleanup_middleware:

        @app.middleware('http')
        async def ensure_state_cleanup_started(request: Request, call_next):
            # _ensure_state_cleanup_started already warn-and-swallows backend errors;
            # anything escaping it is a programming bug worth surfacing.
            await get_servable()._ensure_state_cleanup_started()
            return await call_next(request)

    @app.middleware('http')
    async def catch_unhandled_exceptions(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error('Unhandled HTTP error (%s)', type(exc).__name__)
            # Last-resort 500 uses the same ErrorPayload wire shape
            # (Server category keeps the traceback).
            request_id = getattr(request.state, 'request_id', None) or ''
            payload = build_error_payload(
                _unhandled_error_summary(exc),
                category=ErrorCategory.Server,
                error_code=500,
                request_id=request_id,
                traceback_text=tb,
            )
            return JSONResponse(status_code=500, content=payload.model_dump(mode='json', exclude_none=True))

    @app.middleware('http')
    async def verify_token(request: Request, call_next):
        return await verify_request_token(request=request, call_next=call_next)

    app.middleware('http')(create_tracing_middleware(component))
    app.middleware('http')(create_metrics_middleware(component))

    if attach_replica_id_header:

        @app.middleware('http')
        async def inject_replica_id(request: Request, call_next):
            response = await call_next(request)
            try:
                ctx = serve.get_replica_context()
                response.headers['X-Twinkle-Replica-Id'] = ctx.replica_id.unique_id
            except Exception:
                pass
            return response

    register_routes(app, get_servable)
    return app


def bind_deployment(
        app: FastAPI,
        servable_cls: type,
        deploy_options: dict[str, Any],
        *,
        deployment_name: str,
        bind_args: tuple = (),
        bind_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Run ``serve.ingress(app)(cls)`` → ``serve.deployment(name=...)`` →
    ``.options(**deploy_options).bind(*bind_args, **bind_kwargs)``."""
    ingress_cls = serve.ingress(app)(servable_cls)
    deployment_cls = serve.deployment(name=deployment_name)(ingress_cls)
    return deployment_cls.options(**deploy_options).bind(*bind_args, **(bind_kwargs or {}))


class LazyCleanupMixin:
    """Lazy first-request ServerState cleanup-start, mixed into all deployment classes.

    ``_state_cleanup_started`` has a class-level default; the first write of
    ``True`` shadows it on the instance.
    """

    _state_cleanup_started: bool = False

    async def _ensure_state_cleanup_started(self) -> None:
        if self._state_cleanup_started:
            return
        try:
            # Idempotent via the ResourceCleanupCoordinator's own start guard.
            await self.state.start_cleanup_task()
        except Exception as e:
            logger.warning('Failed to start ServerState cleanup task (%s)', type(e).__name__)
        else:
            self._state_cleanup_started = True

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reject requests this deployment cannot serve, before enqueue.

Do not add spelling heuristics over passthrough keys: signature reflection cannot
distinguish a misspelling from a parameter read out of ``**kwargs``, so they reject
valid calls; the passthrough region is forwarded as given.
"""
from __future__ import annotations

from enum import StrEnum
from twinkle_server.exceptions import EndpointUnavailableError, RequestRejectedError
from typing import Any, Optional

from twinkle.protocol.types.base import FieldRole, fields_with_role, read_backend_only
from twinkle.utils.logger import get_logger


class BackendCapability(StrEnum):
    """An endpoint that not every backend implements.

    Only the gradient-path splits belong here: Megatron fuses forward and backward, so
    naming ``forward``/``backward`` turns their error into a 501 with alternatives.
    """

    Forward = 'forward'
    Backward = 'backward'
    CalculateLoss = 'calculate_loss'


# Capabilities each backend does NOT provide; absent backends support everything
# (``mock`` is a test double that accepts every call).
_UNSUPPORTED: dict[str, frozenset[str]] = {
    'megatron': frozenset({BackendCapability.Forward, BackendCapability.Backward}),
}

_ALTERNATIVES = 'use `forward_backward` (training) or `forward_only` (inference) instead'


def resolve_backend(service: Any) -> str | None:
    """This deployment's declared backend (``ModelManagement.backend``), or ``None``
    when it has no backend concept; never inferred from class names or request bodies.
    """
    backend = getattr(service, 'backend', None)
    if backend is None:
        # Sampler deployments have no ``backend`` attribute; log the skip at debug
        # since it is normal and happens on every request.
        get_logger().debug('backend-compat preflight skipped: %s exposes no ``backend`` attribute',
                           type(service).__name__)
        return None
    return backend if isinstance(backend, str) else None


def assert_endpoint_available(service: Any, capability: str | None) -> None:
    """Raise 501 when this deployment's backend does not implement ``capability``."""
    if capability is None:
        return
    backend = resolve_backend(service)
    if backend is not None and capability in _UNSUPPORTED.get(backend, frozenset()):
        raise EndpointUnavailableError(f'`{capability}` is not available on the {backend} backend; {_ALTERNATIVES}.')


def assert_backend_fields(service: Any, body: Any) -> None:
    """Raise 422 for a field restricted to a backend other than this deployment's.

    Only non-``None`` values are checked, so restricted fields must stay
    ``Optional[...] = None`` to keep "not sent" distinguishable from "wrong backend".
    """
    backend = resolve_backend(service)
    if backend is None or backend == 'mock':
        return
    offenders = []
    for name, info in fields_with_role(type(body), FieldRole.BackendKwarg).items():
        allowed = read_backend_only(info)
        if allowed and backend not in allowed and getattr(body, name, None) is not None:
            offenders.append((name, allowed))
    if offenders:
        details = '; '.join(f'`{name}` is only supported on {"/".join(allowed)}' for name, allowed in offenders)
        raise RequestRejectedError(
            f'This deployment runs the {backend} backend. {details}. Remove the parameter or target a '
            f'deployment running a supporting backend.',
            error_code=422)


def assert_sampler_weights_supported(service: Any) -> None:
    """Raise 422 when this deployment cannot hand weights to a shared sampler.

    Hybrid weights are a full merged model the multi-tenant sampler cannot swap per
    step/tenant switch, so sampling-based training (GRPO/RL) with Hybrid is refused.
    """
    if getattr(service, 'train_mode', None) == 'hybrid':
        raise RequestRejectedError(
            'Hybrid training does not support saving weights for the sampler on the multi-tenant server, '
            'so sampling-based training (GRPO/RL) with a Hybrid adapter is not supported. Use a LoRA '
            'deployment (no `hybrid` section) for GRPO, or save with is_sampler=False to export the merged '
            'model.',
            error_code=422)


def assert_request_supported(service: Any, body: Any, *, capability: str | None = None) -> None:
    """The single preflight entry point, called from ``run_submit`` before the enqueue.

    Both checks read declared metadata only, so neither can reject a valid request.
    """
    assert_endpoint_available(service, capability)
    assert_backend_fields(service, body)

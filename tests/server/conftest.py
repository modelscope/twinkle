# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared session-scoped Ray runtime and per-test isolation for the server tests.

RayActorBackend instances share the canonical twinkle_state_actor; its store is cleared before each
test (non-default key_prefix actors are left alone). Mock-backed tests prove dispatch, task-queue,
timeout/admission and event-loop behavior only -- validation and NCCL claims require the GPU-gated
test_nccl_safe_*_e2e.py tests against a real server.
"""
from __future__ import annotations

import pytest

#: Same text the root conftest uses for ``@pytest.mark.requires_tinker``.
TINKER_MISSING = 'needs tinker, which is not installed'


# twinkle_server imports tinker.types at module scope; modules needing tinker skip at collection
# with requires_tinker, while tinker-free modules (e.g. the static/ AST checks) must keep running.
class TinkerGatedModule(pytest.Module):

    def _getobj(self):
        try:
            return super()._getobj()
        except pytest.Collector.CollectError as exc:
            if not _missing_tinker(exc):
                raise
            pytest.skip(TINKER_MISSING, allow_module_level=True)


def _missing_tinker(exc: BaseException) -> bool:
    """Whether the collection error chains to ``No module named 'tinker...'``."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ModuleNotFoundError) and (exc.name or '').partition('.')[0] == 'tinker':
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def pytest_pycollect_makemodule(module_path, parent):
    return TinkerGatedModule.from_parent(parent, path=module_path)


@pytest.fixture(scope='session', autouse=True)
def _ray_runtime():
    """Boot a session-scoped Ray runtime so RayActorBackend can attach actors."""
    ray = pytest.importorskip('ray')
    already_running = ray.is_initialized()
    if not already_running:
        # address='local' forces a fresh head: a stale /tmp/ray/ray_current_cluster would make
        # ray.init() auto-connect to a dead cluster and reject num_cpus.
        ray.init(
            address='local',
            ignore_reinit_error=True,
            num_cpus=2,
            log_to_driver=False,
            namespace='twinkle_test',
        )
    yield
    if not already_running and ray.is_initialized():
        ray.shutdown()


@pytest.fixture(autouse=True)
def _reset_canonical_state_actor():
    """Clear the canonical state actor's store before each test function.

    Hypothesis tests reuse the function scope across examples and should call flush_all() themselves.
    """
    import ray

    if not ray.is_initialized():
        yield
        return
    try:
        actor = ray.get_actor('twinkle_state_actor')
    except ValueError:
        actor = None
    if actor is not None:
        try:
            ray.get(actor.flush_all.remote())
        except Exception:
            pass
    yield


@pytest.fixture
def isolated_metrics_registry(monkeypatch):
    from twinkle_server.telemetry.metrics import MetricsRegistry

    monkeypatch.setattr(MetricsRegistry, '_instance', None)

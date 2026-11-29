# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared Ray runtime, per-test isolation, and evidence boundaries.

``RayActorBackend`` is a forwarding wrapper around a detached Ray actor;
instantiating one without an initialized Ray runtime raises
:class:`RuntimeError`. The vast majority of server tests just construct
``RayActorBackend()`` somewhere in their fixtures, so we boot a small Ray
cluster once per test session here instead of opting in module by module.

Two ``RayActorBackend()`` instances created in the same test session share one
canonical actor (``twinkle_state_actor``) by design — that is the whole point
of the actor wrapper. To keep tests independent we clear that actor's store
before each test function. Tests that pin a non-default ``key_prefix`` get
their own actor; this fixture intentionally leaves those alone.

Evidence boundary: every mock-model backend method accepts
``**kwargs`` without argument validation, and the mock enters no real collective.
A mock-backed test therefore proves neither request/argument validation nor NCCL
behavior (asymmetric failure, collective mis-pairing, ReduceScatter, etc.). It may
prove only backend dispatch, task-queue behavior, timeout/admission mechanisms,
and event-loop responsiveness. Validation and NCCL claims require the GPU-gated
``test_nccl_safe_*_e2e.py`` tests against a real server. The contract suite covers
all five apps; Tinker compatibility follows the pinned 0.16.1 SDK wire values.
"""
from __future__ import annotations

import pytest

#: Same text the root conftest uses for ``@pytest.mark.requires_tinker``.
TINKER_MISSING = 'needs tinker, which is not installed'


# ``twinkle_server`` speaks the tinker wire format all the way down -- ``server/common/datum.py`` and
# the model backends import ``tinker.types`` at module scope -- so without the SDK most modules here
# fail to import. A module-level ``importorskip`` used to take the whole subtree down with it, the AST
# checks under ``static/`` included; those import no tinker and must keep running. A module that
# does need tinker skips at collection with the ``requires_tinker`` reason instead of erroring.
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
        # address='local' forces a fresh head: a stale /tmp/ray/ray_current_cluster left by a
        # killed/shut-down run would otherwise make ray.init() auto-connect to a dead cluster
        # and reject num_cpus ("When connecting to an existing cluster...").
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

    Hypothesis property tests reuse the function scope across examples and
    so should call the actor's explicit ``flush_all()`` test hook themselves.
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

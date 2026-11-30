# Copyright (c) ModelScope Contributors. All rights reserved.
"""RayHelper session sync: first sync must not discard caller-installed state.

``_sync_session`` exists to drop a *previous* session's unreachable handles when the Ray session
changed underneath the process. On the first sync there is no previous session, and dropping there
discards a resource manager the caller already installed from an owned allocation
(``server/sampler/app.py``, ``server/model/runtime.py``). ``initialize`` then builds a second one,
producing a duplicate GPU placement group that deadlocks every ``swift deploy`` sampler startup.
"""
import pytest

# Starts a real local Ray cluster: the daily tier, not the PR tier.
pytestmark = pytest.mark.slow

ray = pytest.importorskip('ray')

from twinkle.infra._ray.ray_helper import RayHelper  # noqa: E402


@pytest.fixture
def live_session():
    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True, logging_level='ERROR')
    saved = (RayHelper._session_name, RayHelper.resource_manager)
    yield ray.get_runtime_context().get_session_name()
    RayHelper._session_name, RayHelper.resource_manager = saved
    ray.shutdown()


def test_first_sync_preserves_an_installed_resource_manager(live_session):
    installed = object()
    RayHelper._session_name = None
    RayHelper.resource_manager = installed
    RayHelper._sync_session()
    assert RayHelper.resource_manager is installed
    assert RayHelper._session_name == live_session


def test_reconnecting_to_the_same_session_keeps_state(live_session):
    installed = object()
    RayHelper._session_name = live_session
    RayHelper.resource_manager = installed
    RayHelper._sync_session()
    assert RayHelper.resource_manager is installed


def test_a_genuine_session_change_still_drops_stale_state(live_session):
    RayHelper._session_name = 'session_that_no_longer_exists'
    RayHelper.resource_manager = object()
    RayHelper._registry = object()
    RayHelper._sync_session()
    assert RayHelper.resource_manager is None
    assert RayHelper._registry is None
    assert RayHelper._session_name == live_session

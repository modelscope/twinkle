# Copyright (c) ModelScope Contributors. All rights reserved.
"""Dedicated file: this test tears Ray down, so a file-scoped fixture must own Ray's
lifecycle instead of sharing the session runtime with other server tests."""
from __future__ import annotations

import pytest

ray = pytest.importorskip('ray')

from twinkle_server.config.persistence import PersistenceConfig  # noqa: E402
from twinkle_server.state.backend.factory import create_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _own_ray_lifecycle():
    """Own a fresh Ray runtime for this module so tests can shut it down
    without breaking the session runtime used by other server tests."""
    was_running = ray.is_initialized()
    if was_running:
        ray.shutdown()
    yield
    if ray.is_initialized():
        ray.shutdown()
    if was_running:
        # address='local': a stale ray_current_cluster file would make auto-detection
        # connect to the dead session cluster and reject num_cpus.
        ray.init(
            address='local',
            ignore_reinit_error=True,
            num_cpus=2,
            log_to_driver=False,
            namespace='twinkle_test',
        )


def test_create_backend_memory_mode_requires_ray_initialized() -> None:
    """Without an initialized Ray runtime memory mode must fail loudly,
    rather than silently fall back to a per-process dict."""
    assert not ray.is_initialized()
    config = PersistenceConfig(mode='memory')
    with pytest.raises(RuntimeError, match='Ray'):
        create_backend(config)

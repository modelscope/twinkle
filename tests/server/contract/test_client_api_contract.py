# Copyright (c) ModelScope Contributors. All rights reserved.
"""Client-API wire-surface guards: the committed route inventory is the real drift guard; the
generated full-surface baseline can only prove the extractor runs, covers all apps, and round-trips."""
from __future__ import annotations

import json

import pytest

from tests.server.contract.client_api_harness import (extract_full_surface, extract_route_inventory,
                                                      load_route_inventory)

_APPS = {'data_plane', 'gateway', 'model', 'processor', 'sampler'}


def test_route_inventory_matches_committed_snapshot():
    current = extract_route_inventory()
    committed = load_route_inventory()
    assert set(current) == _APPS

    diffs = []
    for app in sorted(set(current) | set(committed)):
        cur_routes, old_routes = current.get(app, {}), committed.get(app, {})
        for key in sorted(set(cur_routes) | set(old_routes)):
            if cur_routes.get(key) != old_routes.get(key):
                diffs.append(f'  [{app}] {key}: committed={old_routes.get(key)} current={cur_routes.get(key)}')
    assert not diffs, ('Client-facing route surface differs from the committed inventory.\n'
                       'If the change is intentional, regenerate and review the diff:\n'
                       '  python -m tests.server.contract.update_baseline\n' + '\n'.join(diffs))


def test_full_surface_extraction_is_self_consistent():
    # Scoped to what a self-generated snapshot can prove: the extractor works.
    surface = extract_full_surface()
    assert set(surface) == _APPS
    for app, contract in surface.items():
        assert contract['paths'], f'{app} exposed no routes'
    assert json.loads(json.dumps(surface, sort_keys=True)) == surface


def test_schedule_task_and_wait_removed():
    # Future records replace the in-process blocking wait.
    from twinkle_server.task_queue.mixin import TaskQueueMixin
    assert not hasattr(TaskQueueMixin, 'schedule_task_and_wait')
    assert hasattr(TaskQueueMixin, 'submit_and_peek')


def test_new_client_types_importable():
    # The only permitted client-side additions.
    import twinkle.protocol.types.base as base
    import twinkle.protocol.types.errors as errors

    for symbol in ('StrictRequest', 'ResponseModel', 'DataModel', 'backend_only'):
        assert hasattr(base, symbol)
    for symbol in ('ErrorPayload', 'ErrorCategory', 'QueueState'):
        assert hasattr(errors, symbol)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))

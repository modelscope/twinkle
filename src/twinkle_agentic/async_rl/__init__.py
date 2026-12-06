# Copyright (c) ModelScope Contributors. All rights reserved.

"""Control-plane primitives for async RL; public names resolve lazily via PEP 562 ``__getattr__``."""

from __future__ import annotations

import importlib

#: Public name -> defining submodule; only names with consumers outside this package live here.
_EXPORTS = {
    'ClusterAdapter': 'cluster_adapter',
    'StreamingDriver': 'streaming_driver',
    'engine_memory_fraction': 'cluster_adapter',
    'estimate_plan': 'cluster_adapter',
    'resource_device_groups': 'cluster_adapter',
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Import and cache ``name`` from its defining submodule on first access (PEP 562)."""
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(f'.{module_name}', __name__), name)
        globals()[name] = value  # cache, so __getattr__ is not hit again for that name
        return value
    # Not a re-exported name: fall back to importing a submodule of the same name, so
    # ``from twinkle_agentic.async_rl import <submodule>`` keeps working.
    try:
        module = importlib.import_module(f'.{name}', __name__)
    except ImportError as exc:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from exc
    globals()[name] = module
    return module


def __dir__():
    return sorted(__all__)

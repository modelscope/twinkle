# Copyright (c) ModelScope Contributors. All rights reserved.
"""Mapping-driven kernel replacement.

Public symbols:

- :func:`kernelize`              apply ``mapping`` to a model
- :func:`kernelize_required`     install the functional kernels every model host needs
- :func:`hub`                    build a Hub kernel reference
- :class:`KernelChoice`          per-target op + backend-priority selection
- :data:`DEFAULT_KERNEL_CONFIG`  the built-in default mapping (copy/merge to customize)
- :data:`REQUIRED_KERNEL_CONFIG` the functional subset installed by ``kernelize_required``
"""
from . import ops  # noqa: F401  triggers built-in op registration (must happen before the first kernelize() call)
from .config import DEFAULT_KERNEL_CONFIG, REQUIRED_KERNEL_CONFIG
from .core import hub, kernelize, kernelize_required
from .registry import KernelChoice

__all__ = ['kernelize', 'kernelize_required', 'hub', 'KernelChoice', 'DEFAULT_KERNEL_CONFIG', 'REQUIRED_KERNEL_CONFIG']

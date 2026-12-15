# Copyright (c) ModelScope Contributors. All rights reserved.
"""geglu op registration: npu / liger implementations, forward-level replacement for gemma-family MLPs."""

from __future__ import annotations

from ...registry import KernelImpl, is_liger_available, is_npu_available, lazy_import, register_op

register_op(
    'geglu',
    implementations={
        'npu':
        KernelImpl(
            load=lazy_import('twinkle.kernel.ops.geglu.npu:npu_geglu_forward'),
            available=is_npu_available,
        ),
        'liger':
        KernelImpl(
            load=lazy_import('twinkle.kernel.ops.geglu.liger:liger_geglu_forward'),
            available=is_liger_available,
        ),
    },
)

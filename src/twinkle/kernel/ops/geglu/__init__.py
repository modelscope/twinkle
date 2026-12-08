# Copyright (c) ModelScope Contributors. All rights reserved.
"""注册 GeGLU 的 NPU 和 Liger 后端，用于替换 Gemma 系列模型中 MLP 的前向计算。"""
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

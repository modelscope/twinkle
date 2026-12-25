# Copyright (c) ModelScope Contributors. All rights reserved.
"""rms_norm / gated_rms_norm op registration.

Both NPU and Liger RMSNorm backends dispatch family-specific adapters by mapping
target: gemma4 -> offset=0.0 (with optional ``with_scale=False``); gemma* /
qwen3_5* / qwen4_moe* -> zero-centered residual parameterization (``1 + weight``);
everything else -> the standard RMSNorm replacement.
"""

from __future__ import annotations

from typing import Any

from ...registry import KernelImpl, is_liger_available, is_npu_available, lazy_import, register_op


def _npu_rms_norm_load(target: Any):
    if target is None:
        name = ''
    elif isinstance(target, str):
        name = target
    else:
        name = f'{target.__module__}.{target.__qualname__}'
    if 'gemma4' in name:
        from .npu import NpuRMSNormGemma4 as cls
    elif ('gemma' in name or ('qwen4_moe' in name and 'Vision' not in name)
          or ('qwen3_5' in name and 'Vision' not in name)):
        from .npu import NpuRMSNormZeroCentered as cls
    else:
        from .npu import NpuRMSNorm as cls
    return cls


def _liger_rms_norm_load(target: Any):
    name = target if isinstance(target, str) else f'{target.__module__}.{target.__qualname__}'
    if 'gemma4' in name:
        from .liger import LigerRMSNormGemma4Replacement as cls
    elif 'gemma' in name:
        from .liger import LigerRMSNormGemmaReplacement as cls
    elif 'qwen3_5' in name:
        from .liger import LigerRMSNormQwen35Replacement as cls
    else:
        from .liger import LigerRMSNormReplacement as cls
    return cls


register_op(
    'rms_norm',
    implementations={
        'npu': KernelImpl(
            load=_npu_rms_norm_load,
            available=is_npu_available,
        ),
        'liger': KernelImpl(
            load=_liger_rms_norm_load,
            available=is_liger_available,
        ),
    },
)

# Gated RMSNorm (qwen3_5 / qwen4_moe families, forward-level replacement); no liger impl
register_op(
    'gated_rms_norm',
    implementations={
        'npu':
        KernelImpl(
            load=lazy_import('twinkle.kernel.ops.rms_norm.npu:npu_gated_rms_norm_forward'),
            available=is_npu_available,
        ),
    },
)

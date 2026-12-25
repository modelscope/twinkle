# Copyright (c) ModelScope Contributors. All rights reserved.
"""swiglu op registration: npu / liger implementations, class-forward replacement."""
from __future__ import annotations

from ...registry import KernelImpl, is_liger_available, is_npu_available, lazy_import, register_op


def _swiglu_loader(spec):
    load = lazy_import(spec)

    def load_for_target(target=None):
        from ...core import _target_name

        name = _target_name(target).removesuffix('.forward')
        # Both implementations require separate gate_proj, up_proj and down_proj.
        if name in (
                'transformers.models.phi3.modeling_phi3.Phi3MLP',
                'transformers.models.glm4.modeling_glm4.Glm4MLP',
                'transformers.models.mixtral.modeling_mixtral.MixtralBlockSparseTop2MLP',
        ):
            raise ValueError(f'{name} lacks the separate projections required by SwiGLU')
        return load(target)

    return load_for_target


register_op(
    'swiglu',
    implementations={
        'npu':
        KernelImpl(
            load=_swiglu_loader('twinkle.kernel.ops.swiglu.npu:npu_swiglu_forward'),
            available=is_npu_available,
        ),
        'liger':
        KernelImpl(
            load=_swiglu_loader('twinkle.kernel.ops.swiglu.liger:liger_swiglu_forward'),
            available=is_liger_available,
        ),
    },
)

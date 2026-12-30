# Copyright (c) ModelScope Contributors. All rights reserved.
"""Bind native FLA operators for MCore and mcore-bridge using the old import paths."""
from importlib import import_module


def patch_megatron_gdn():
    # Older consumers import all three functions together and set them to None if
    # either convolution or normalization moved. Leave working imports untouched.
    consumers = ('megatron.core.ssm.gated_delta_net', 'mcore_bridge.model.modules.gated_delta_net')
    missing = []
    for name in consumers:
        # The bridge can lazily import its GDN implementation after model setup.
        try:
            module = import_module(name)
        except ImportError:
            continue
        if getattr(module, 'chunk_gated_delta_rule', None) is None:
            missing.append(module)
    if not missing:
        return
    try:
        from fla.modules.norm.l2norm import l2norm

        from twinkle.utils.transformers_utils import load_fla_kernels

        causal_conv1d, chunk_gated_delta_rule = load_fla_kernels()
    except ImportError:
        return

    for module in missing:
        module.causal_conv1d = causal_conv1d
        module.l2norm = l2norm
        module.chunk_gated_delta_rule = chunk_gated_delta_rule
        if hasattr(module, 'HAVE_FLA'):
            module.HAVE_FLA = True

# Copyright (c) ModelScope Contributors. All rights reserved.

import inspect
from functools import wraps
from importlib import metadata

_ORIGINAL_CHUNK_GATED_DELTA_RULE = None


def _fla_l2norm(x, eps=1e-6, output_dtype=None):
    """FLA adds epsilon to the squared norm, even for near-zero vectors."""
    fp32 = x.float()
    return (fp32 * (fp32.square().sum(-1, keepdim=True) + eps).rsqrt()).to(output_dtype or x.dtype)


def _wrap_delta_rule(original):
    signature = inspect.signature(original)
    names = tuple(signature.parameters)
    # MA core_r0.18 uses query/key/value. Newer MA follows FLA and accepts q/k/v.
    if (names[:3] not in (('query', 'key', 'value'), ('q', 'k', 'v')) or names[3:5] != ('g', 'beta')
            or not {'use_qk_l2norm_in_kernel', 'cu_seqlens'}.issubset(names)):
        raise RuntimeError(f'Unsupported MegatronAdaptor GDN signature {signature} for the Twinkle NPU patch.')
    flag = 'use_qk_l2norm_in_kernel'
    flag_index = names.index(flag)

    @wraps(original)
    def chunk_gated_delta_rule(*args, **kwargs):
        # The bridge normally normalizes before this call. Avoid binding on that hot path.
        if len(args) <= flag_index and not kwargs.get(flag):
            return original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        if bound.arguments[flag]:
            for name in names[:2]:
                bound.arguments[name] = _fla_l2norm(bound.arguments[name])
            bound.arguments[flag] = False
        return original(*bound.args, **bound.kwargs)

    return chunk_gated_delta_rule


def _needs_torch_gdn():
    """FLA's conv backward fails to compile on this stack; replacing only conv left nonfinite gradients."""
    import torch

    if not torch.npu.get_device_name().startswith('Ascend950DT'):
        return False
    try:
        return metadata.version('fla-core') == '0.5.2' and metadata.version('triton-ascend') == '3.6.0'
    except metadata.PackageNotFoundError:
        return False


def patch_megatron_gdn(*, native_gdn: bool = False):
    global _ORIGINAL_CHUNK_GATED_DELTA_RULE
    if _ORIGINAL_CHUNK_GATED_DELTA_RULE is not None:
        return
    from megatron_adaptor.patches.megatron import gdn_packed_seq
    from megatron_adaptor.patches.patch_manager import PatchesManager

    original = gdn_packed_seq._npu_chunk_gated_delta_rule
    chunk_gated_delta_rule = _wrap_delta_rule(original)
    # Without FLA, MA also installs its own normalization under the FLA import path.
    norm = PatchesManager.patches_info.get('fla.modules.l2norm.l2norm')
    if native_gdn or _needs_torch_gdn() or (norm is not None and norm.patch_func is gdn_packed_seq._npu_l2norm):
        from twinkle.utils import get_logger
        get_logger().info('Using MegatronAdaptor torch GDN kernels for mcore-bridge.')
        from mcore_bridge.model.modules import gated_delta_net
        gated_delta_net.causal_conv1d = gdn_packed_seq._npu_causal_conv1d
        gated_delta_net.l2norm = _fla_l2norm
        gated_delta_net.chunk_gated_delta_rule = chunk_gated_delta_rule
    _ORIGINAL_CHUNK_GATED_DELTA_RULE = original
    # Refresh direct fallback imports as well as the optional FLA dummy export.
    target = 'megatron_adaptor.patches.megatron.gdn_packed_seq._npu_chunk_gated_delta_rule'
    PatchesManager.register_patch(target, chunk_gated_delta_rule)
    PatchesManager.patches_info[target].apply_patch()
    target = 'fla.ops.gated_delta_rule.chunk_gated_delta_rule'
    patch = PatchesManager.patches_info.get(target)
    if patch is not None and patch.patch_func is original:
        PatchesManager.register_patch(target, chunk_gated_delta_rule, force_patch=True)
        patch.apply_patch()
        # Bridge imports convolution from a newer FLA path than Adaptor's dummy export.
        from mcore_bridge.model.mm_gpts import qwen3_5
        if qwen3_5._fla_causal_conv1d is None:
            qwen3_5._fla_causal_conv1d = gdn_packed_seq._npu_causal_conv1d

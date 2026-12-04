# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen3.5 Flash Linear Attention enablement for Ascend NPU.

Delegates to fla's native operators (``fla.modules.convolution.causal_conv1d``
and ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``) so that no MindSpeed
or twinkle-own Triton kernels are referenced. The fla package ships its own
Ascend-backend dispatch (see ``fla/backends``), so the same call path works on
NPU without a vendor-specific reimplementation.

This mirrors the ms-swift approach (``swift.model.npu_patch.mindspeed.
patch_mindspeed_fla_gdn_implementation``) which prefers upstream fla over
MindSpeed's GDN implementation.
"""

from __future__ import annotations
import importlib
import os
import sys
from dis import get_instructions
from inspect import unwrap
from types import MethodType

import torch

from twinkle import get_logger
from twinkle.utils.transformers_utils import is_gated_delta_net

logger = get_logger()


def _is_env_enabled(var: str, default: bool = True) -> bool:
    env = os.environ.get(var, "").lower().strip()
    if not env:
        return default
    if env in ("1", "true", "on", "yes"):
        return True
    if env in ("0", "false", "off", "no"):
        return False
    return default


def _import_optional(name: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def is_npu_tensor(tensor) -> bool:
    return tensor.device.type == "npu"


def load_npu_fla_ops():
    try:
        from fla.modules.convolution import causal_conv1d
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning("[NPU] [FLA] fla native operators unavailable: %s", exc)
        return None
    return causal_conv1d, chunk_gated_delta_rule


def causal_conv1d_channel_first(conv, x, weight, bias=None, activation=None, *, cu_seqlens=None):
    """Adapt the native HF [B, D, T] convolution to FLA's [B, T, D] API."""
    y, _ = conv(
        x=x.transpose(1, 2).contiguous(), weight=weight, bias=bias, activation=activation, cu_seqlens=cu_seqlens
    )
    if y.ndim == 2:
        y = y.unsqueeze(0)
    return y.transpose(1, 2).contiguous()


def installed_fla_ops(layer):
    """The ``(causal_conv1d, chunk_gated_delta_rule)`` FLA operators installed on ``layer``, or ``None``."""
    return getattr(layer, "_twinkle_npu_fla_ops", None)


def _calls_global_operators(layer) -> bool:
    # Transformers >= 5.15 resolves the GatedDeltaNet operators as modeling-module globals
    # (``causal_conv1d_fn``, directly or through ``causal_conv1d_forward``); older releases
    # call the ``self.causal_conv1d_fn`` / ``self.chunk_gated_delta_rule`` instance attributes.
    forward = unwrap(type(layer).forward)
    names = {i.argval for i in get_instructions(forward) if i.opname == "LOAD_GLOBAL"}
    return bool(names & {"causal_conv1d_fn", "causal_conv1d_forward"})


def _install_global_conv(layer, conv) -> bool:
    # HF already routes the gated delta rule to fla on NPU; only the convolution falls back to
    # torch, which also cannot keep packed sequences apart. Swap that one modeling global and
    # leave the layer forward untouched, so class-level wrappers (e.g. Ulysses SP) still run.
    module = sys.modules[type(layer).__module__]
    orig = getattr(module, "causal_conv1d_fn", None)
    if orig is None:
        return False
    if getattr(orig, "_twinkle_npu_fla_conv", False):
        return True

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs):
        # FLA has no dilated convolution (Qwen4Exp's PLE short conv), so that keeps HF's path.
        if not is_npu_tensor(hidden_states) or dilation != 1:
            if dilation != 1:
                kwargs["dilation"] = dilation
            return orig(hidden_states, weight, bias, activation=activation, **kwargs)
        cu_seqlens = kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens"))
        if cu_seqlens is not None:
            cu_seqlens = cu_seqlens.to(dtype=torch.int32, device=hidden_states.device)
        return causal_conv1d_channel_first(conv, hidden_states, weight, bias, activation, cu_seqlens=cu_seqlens)

    causal_conv1d_fn.__wrapped__ = orig
    causal_conv1d_fn._twinkle_npu_fla_conv = True
    module.causal_conv1d_fn = causal_conv1d_fn
    return True


def _install_instance_operators(layer, ops) -> bool:
    # Legacy HF calls instance operators, using self.conv1d when the conv
    # callable is absent. Leave the native split between chunk and decode intact.
    conv, chunk = ops
    old_conv = layer.causal_conv1d_fn
    old_chunk = layer.chunk_gated_delta_rule

    def dispatch_conv(mod, x, weight, bias=None, activation=None, seq_idx=None):
        if is_npu_tensor(x):
            return causal_conv1d_channel_first(conv, x, weight, bias, activation)
        if old_conv is not None:
            return old_conv(x=x, weight=weight, bias=bias, activation=activation, seq_idx=seq_idx)
        return mod.act(mod.conv1d(x)[..., : x.shape[-1]])

    def dispatch_chunk(q, k, v, *args, **kwargs):
        return (chunk if is_npu_tensor(q) else old_chunk)(q, k, v, *args, **kwargs)

    layer.causal_conv1d_fn = MethodType(dispatch_conv, layer)
    layer.chunk_gated_delta_rule = dispatch_chunk
    return True


def _install_layer(layer, ops) -> bool:
    if _calls_global_operators(layer):
        installed = _install_global_conv(layer, ops[0])
    elif all(hasattr(layer, name) for name in ("causal_conv1d_fn", "chunk_gated_delta_rule")):
        installed = _install_instance_operators(layer, ops)
    else:
        installed = False
    if not installed:
        logger.warning("[NPU] [FLA] Unsupported forward for %s; keeping native kernels", type(layer).__name__)
        return False
    layer._twinkle_npu_fla_ops = ops
    return True


def apply_qwen3_5_fla(model=None) -> int:
    """Install Ascend FLA for the GatedDeltaNet layers of ``model``; return the newly patched layer count.

    On Transformers >= 5.15 the convolution swap is a modeling-module global, so NPU inputs of every
    layer of that class use it; inputs on other devices keep HF's own path.
    """
    if not _is_env_enabled("TWINKLE_NPU_FLA", default=True):
        logger.info("[NPU] [FLA] Disabled by TWINKLE_NPU_FLA")
        return 0

    layers = (
        []
        if model is None
        else [
            layer
            for layer in model.modules()
            if is_gated_delta_net(layer) and not installed_fla_ops(layer)
        ]
    )
    if not layers:
        return 0
    if _import_optional("torch_npu") is None:
        logger.info("[NPU] [FLA] Skip: torch_npu unavailable")
        return 0
    ops = load_npu_fla_ops()
    if ops is None:
        return 0

    patched_instances = sum(_install_layer(layer, ops) for layer in layers)
    if patched_instances:
        logger.info("[NPU] [FLA] Patched %d linear attention instance(s)", patched_instances)
    return patched_instances

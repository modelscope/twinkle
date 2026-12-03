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
from dis import get_instructions
from functools import wraps
from inspect import signature, unwrap
from types import FunctionType, MethodType

from twinkle import get_logger
from twinkle.utils.utils import call_with_supported_kwargs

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


_QWEN_GDN_CLASSES = {
    "transformers.models.qwen3_5.modeling_qwen3_5": "Qwen3_5GatedDeltaNet",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe": "Qwen3_5MoeGatedDeltaNet",
    "transformers.models.qwen4_exp.modeling_qwen4_exp": "Qwen4ExpTextGatedDeltaNet",
}


def is_qwen35_gdn(layer, *, include_qwen4=False) -> bool:
    cls = type(layer)
    return _QWEN_GDN_CLASSES.get(cls.__module__) == cls.__name__ and (
        include_qwen4 or cls.__name__ != "Qwen4ExpTextGatedDeltaNet"
    )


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


def _native_forward(layer):
    # Twinkle's class-level SP and padding wrappers may already have been
    # installed by another model. Stop before unwrapping the native HF decorator.
    return unwrap(type(layer).forward, stop=lambda fn: not fn.__globals__["__name__"].startswith("twinkle."))


_ALLOWED_FORWARD_WRAPPERS = {
    "transformers.integrations.accelerate",
    "transformers.utils.deprecation",
    "kernels._internals.layer.layer",
}


def _install_layer(layer, ops):
    conv, chunk = ops
    origin = _native_forward(layer)
    native = unwrap(origin)
    global_names = {i.argval for i in get_instructions(native) if i.opname == "LOAD_GLOBAL"}
    has_conv_fn = "causal_conv1d_fn" in global_names
    has_conv_forward = "causal_conv1d_forward" in global_names
    if "torch_chunk_gated_delta_rule" in global_names and (has_conv_fn or has_conv_forward):

        def native_conv(x, weight, bias=None, activation=None, **kwargs):
            return causal_conv1d_channel_first(
                conv, x, weight, bias, activation, cu_seqlens=kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens"))
            )

        def native_conv_forward(conv1d, hidden_states, cache, layer_idx, activation=None, state_idx=0, **kwargs):
            if cache is not None:
                return native.__globals__["causal_conv1d_forward"](
                    conv1d, hidden_states, cache, layer_idx, activation=activation, state_idx=state_idx, **kwargs
                )
            return causal_conv1d_channel_first(
                conv,
                hidden_states,
                conv1d.weight.squeeze(1),
                conv1d.bias,
                activation,
                cu_seqlens=kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens")),
            )

        def native_chunk(
            q, k, v, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens=None, **kwargs
        ):
            return chunk(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                cu_seqlens=cu_seqlens,
            )

        # Keep HF's mask, projection, state and output logic, but resolve its
        # two training kernels from a private namespace instead of rewriting HF globals.
        overrides = {"torch_chunk_gated_delta_rule": native_chunk}
        if has_conv_fn:
            overrides["causal_conv1d_fn"] = native_conv
        if has_conv_forward:
            overrides["causal_conv1d_forward"] = native_conv_forward
        namespace = dict(native.__globals__, **overrides)
        forward = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
        forward.__kwdefaults__ = native.__kwdefaults__

        wrappers = []
        cur = origin
        while cur is not native:
            wrappers.append(cur)
            cur = getattr(cur, "__wrapped__", None)
            if cur is None:
                logger.warning("[NPU] [FLA] Unsupported forward decorator for %s", type(layer).__name__)
                return False
        for wrapper in reversed(wrappers):
            mod_name = wrapper.__globals__.get("__name__") if hasattr(wrapper, "__globals__") else None
            if mod_name not in _ALLOWED_FORWARD_WRAPPERS:
                logger.warning("[NPU] [FLA] Unsupported forward decorator for %s", type(layer).__name__)
                return False
            if mod_name == "transformers.integrations.accelerate":
                # HF's forward takes conv1d.weight directly, so invoke the child's offload hooks.
                forward = wrapper.__globals__["force_accelerate_hooks"]("conv1d")(forward)

        native_params = signature(native).parameters

        @wraps(origin)
        def dispatch(mod, hidden_states, *args, **kwargs):
            cls = type(mod)
            if getattr(cls, "_twinkle_sp_linear_patched", False):
                from twinkle.model.transformers.strategy.sequence_parallel import _attention_context
                from twinkle.model.transformers.strategy.sequence_parallel.linear_attention_sp import _sp_is_enabled

                context = (
                    kwargs["sequence_parallel_context"]
                    if "sequence_parallel_context" in kwargs
                    else _attention_context(mod)
                )
                if _sp_is_enabled(context):
                    return cls.forward(mod, hidden_states, *args, **kwargs)
            has_cache = (
                (len(args) > 0 and args[0] is not None)
                or kwargs.get("cache") is not None
                or kwargs.get("cache_params") is not None
            )
            if has_cache or not is_npu_tensor(hidden_states):
                return cls.forward(mod, hidden_states, *args, **kwargs)
            if "cache_params" in kwargs and "cache_params" not in native_params and "cache" in native_params:
                cache_val = kwargs.pop("cache_params")
                kwargs.setdefault("cache", cache_val)
            return call_with_supported_kwargs(forward, mod, hidden_states, *args, **kwargs)

        layer.forward = MethodType(dispatch, layer)
    elif all(hasattr(layer, name) for name in ("causal_conv1d_fn", "chunk_gated_delta_rule")):
        # Legacy HF calls instance operators, using self.conv1d when the conv
        # callable is absent. Leave the native split between chunk and decode intact.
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
    else:
        logger.warning("[NPU] [FLA] Unsupported forward for %s; keeping native kernels", type(layer).__name__)
        return False

    layer._twinkle_npu_fla_ops = ops
    cls = type(layer)
    if hasattr(cls, "kernel_layer_name") and not getattr(cls, "_twinkle_npu_kernel_condition_patched", False):
        orig_cond = getattr(cls, "kernel_condition", None)
        cls.kernel_condition = staticmethod(
            lambda mod, _orig=orig_cond: False
            if getattr(mod, "_twinkle_npu_fla_ops", None)
            else (_orig(mod) if _orig else True)
        )
        cls._twinkle_npu_kernel_condition_patched = True
    return True


def apply_qwen3_5_fla(model=None) -> int:
    """Install Ascend FLA on the supplied model only; return newly patched layer count."""
    if not _is_env_enabled("TWINKLE_NPU_FLA", default=True):
        logger.info("[NPU] [FLA] Disabled by TWINKLE_NPU_FLA")
        return 0

    layers = (
        []
        if model is None
        else [
            layer
            for layer in model.modules()
            if is_qwen35_gdn(layer, include_qwen4=True) and not getattr(layer, "_twinkle_npu_fla_ops", None)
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

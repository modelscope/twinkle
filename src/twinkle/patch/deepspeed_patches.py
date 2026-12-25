# Copyright (c) ModelScope Contributors. All rights reserved.
from functools import wraps
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Type

from twinkle.patch import Patch

if TYPE_CHECKING:
    import torch.nn as nn

# model_type -> (import_path, class_name) for MoE leaf module resolution.
_MOE_LEAF_MAP: Dict[str, Tuple[str, str]] = {
    'qwen3_vl_moe': ('transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe', 'Qwen3VLMoeTextSparseMoeBlock'),
    'qwen3_omni_moe':
    ('transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe', 'Qwen3OmniMoeThinkerTextSparseMoeBlock'),
    'qwen2_moe': ('transformers.models.qwen2_moe.modeling_qwen2_moe', 'Qwen2MoeSparseMoeBlock'),
    'qwen3_moe': ('transformers.models.qwen3_moe.modeling_qwen3_moe', 'Qwen3MoeSparseMoeBlock'),
    'gemma4': ('transformers.models.gemma4.modeling_gemma4', 'Gemma4TextExperts'),
    'glm4_moe': ('transformers.models.glm4_moe.modeling_glm4_moe', 'Glm4MoeMoE'),
    'glm4_moe_lite': ('transformers.models.glm4_moe_lite.modeling_glm4_moe_lite', 'Glm4MoeLiteMoE'),
    'glm4v_moe': ('transformers.models.glm4v_moe.modeling_glm4v_moe', 'Glm4vMoeTextMoE'),
    'gpt_oss': ('transformers.models.gpt_oss.modeling_gpt_oss', 'GptOssMLP'),
    'llama4': ('transformers.models.llama4.modeling_llama4', 'Llama4TextMoe'),
    'qwen3_next': ('transformers.models.qwen3_next.modeling_qwen3_next', 'Qwen3NextSparseMoeBlock'),
    'olmoe': ('transformers.models.olmoe.modeling_olmoe', 'OlomoeSparseMoeBlock'),
    'qwen3_5_moe': ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeSparseMoeBlock'),
    'qwen4_exp': ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextSparseMoeBlock'),
    'qwen4_moe': ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextSparseMoeBlock'),
    'glm_moe_dsa': ('transformers.models.glm_moe_dsa.modeling_glm_moe_dsa', 'GlmMoeDsaMoE'),
}

# Shared idempotency marker: each patch class checks it on its own patched attribute.
_MARKER = '_twinkle_deepspeed_patch'


class DeepSpeedLeafModulesPatch(Patch):
    """Mark MoE blocks as ZeRO-3 leaf modules so expert parameters are partitioned as a group.

    Resolves the MoE block class by ``model.config.model_type`` via a static map; for
    trust_remote_code models not in the map, scans for class names ending ``MoE`` /
    ``SparseMoeBlock``. Permanent patch: ``unpatch`` is a no-op.
    """

    def __call__(self, module: 'nn.Module', *args, **kwargs):
        try:
            model_type = module.config.model_type
        except Exception:
            return module

        leaf_modules = self._resolve_leaf_modules(module, model_type)
        if leaf_modules:
            from deepspeed.utils import set_z3_leaf_modules
            set_z3_leaf_modules(module, leaf_modules)
        return module

    @staticmethod
    def _resolve_leaf_modules(
        model: 'nn.Module',
        model_type: str,
    ) -> Optional[List[Type]]:
        entry = _MOE_LEAF_MAP.get(model_type)
        if entry is not None:
            import importlib
            module_path, class_name = entry
            try:
                mod = importlib.import_module(module_path)
                leaf_cls = getattr(mod, class_name)
            except (ImportError, AttributeError):
                pass
            else:
                # A mapped family may have dense variants without the MoE class; only mark leaf
                # modules that actually exist, or set_z3_leaf_modules raises on dense models.
                if any(isinstance(sub, leaf_cls) for sub in model.modules()):
                    return [leaf_cls]

        # trust_remote_code fallback: scan for MoE block by class name
        for sub in model.modules():
            cn = type(sub).__name__
            if cn.endswith('MoE') or cn.endswith('SparseMoeBlock'):
                return [type(sub)]
        return None

    def unpatch(self, module: 'nn.Module', *args, **kwargs):
        pass


class DeepSpeedParamWrapperPatch(Patch):
    """Patch ``ParamWrapper.get_param`` for ZeRO-3 compatibility.

    A ``NOT_AVAILABLE`` param's ``.data`` placeholder has wrong shape/ndim; callers only need
    metadata, so build a stride-0 tensor from ``ds_shape`` + ``expand`` (O(1) memory, no gather).
    Temporary patch: ``unpatch`` restores the original method.
    """

    def __call__(self, module: 'nn.Module', *args, **kwargs):
        try:
            from peft.tuners.lora.layer import ParamWrapper
        except ImportError:
            return module

        # Idempotent: a second apply must not stack a wrapper on the wrapper.
        if getattr(ParamWrapper.get_param, _MARKER, False):
            return module

        self._origin = ParamWrapper.get_param
        origin = self._origin

        def _get_param_patched(wrapper_self):
            param = origin(wrapper_self)
            if hasattr(param, 'ds_id'):
                from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
                if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                    ds_shape = param.ds_shape
                    ones = tuple(1 for _ in ds_shape)
                    import torch
                    fake = torch.empty(ones, dtype=param.dtype, device=param.device)
                    if param.requires_grad and param.dtype.is_floating_point:
                        fake.requires_grad_(True)
                    return fake.expand(ds_shape)
            return param

        setattr(_get_param_patched, _MARKER, True)
        ParamWrapper.get_param = _get_param_patched
        return module

    def unpatch(self, module: 'nn.Module', *args, **kwargs):
        try:
            from peft.tuners.lora.layer import ParamWrapper
            ParamWrapper.get_param = self._origin
        except (ImportError, AttributeError):
            pass


class DeepSpeedModulesToSavePatch(Patch):
    """Patch ``ModulesToSaveWrapper.__setattr__`` to propagate ``ds_grads_remaining`` to all
    ``modules_to_save`` sub-modules, keeping ZeRO-3 gradient tracking consistent.

    Permanent patch: ``_patched`` class flag prevents double-application; ``unpatch`` is a no-op.
    """

    def __call__(self, module: 'nn.Module', *args, **kwargs):
        from peft.utils import ModulesToSaveWrapper

        if getattr(ModulesToSaveWrapper, '_patched', False):
            return module

        ModulesToSaveWrapper._patched = True
        old_setattr = ModulesToSaveWrapper.__setattr__
        self._old_setattr = old_setattr

        def _patched_setattr(wrapper_self, name, value):
            old_setattr(wrapper_self, name, value)
            if name == 'ds_grads_remaining':
                for sub in wrapper_self.modules_to_save.values():
                    sub.ds_grads_remaining = value

        ModulesToSaveWrapper.__setattr__ = _patched_setattr
        return module

    def unpatch(self, module: 'nn.Module', *args, **kwargs):
        pass


class DeepSpeedHookReorderPatch(Patch):
    """Reorder forward pre-hooks after ``deepspeed.initialize``.

    Application-level hooks registered before initialization must run after DeepSpeed's own
    hooks: record pre-existing hook IDs, call the original initialize, move them to the end.
    Temporary patch: ``unpatch`` restores ``deepspeed.initialize``.
    """

    def __call__(self, module: 'nn.Module', *args, **kwargs):
        import deepspeed

        # Idempotent: a second apply must not stack a wrapper on the wrapper.
        if getattr(deepspeed.initialize, _MARKER, False):
            return module

        self._origin_init = deepspeed.initialize

        model = module
        origin_init = self._origin_init

        @wraps(origin_init)
        def _initialize(*args, **kwargs):
            pre_hook_ids = list(model._forward_pre_hooks.keys())
            res = origin_init(*args, **kwargs)
            for hook_id in pre_hook_ids:
                model._forward_pre_hooks.move_to_end(hook_id)
            return res

        setattr(_initialize, _MARKER, True)
        deepspeed.initialize = _initialize
        return module

    def unpatch(self, module: 'nn.Module', *args, **kwargs):
        import deepspeed
        if hasattr(self, '_origin_init'):
            deepspeed.initialize = self._origin_init

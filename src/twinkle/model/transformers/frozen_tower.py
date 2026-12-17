# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import torch
import torch.nn as nn
from collections.abc import Mapping
from functools import wraps
from types import MethodType

from twinkle.data_format import LANGUAGE_MODEL_ONLY_FLAG
from twinkle.utils import deep_getattr, get_logger

logger = get_logger()

_ORIGINAL_FORWARD_ATTR = '_twinkle_frozen_module_forward'

# Leaf module names that identify a vision tower on a natively multimodal backbone. Keyed on
# the attribute name rather than the class: every model family ships its own tower class, so
# an allowlist of class names silently misses the next family.
VISION_MODULE_NAME_HINTS = ('visual', 'vision_tower', 'vision_model')


def _needs_input_grad(value) -> bool:
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if isinstance(value, Mapping):
        return any(_needs_input_grad(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_needs_input_grad(item) for item in value)
    # An unknown container may carry differentiable tensors: leave the graph alone.
    return not isinstance(value, (type(None), bool, int, float, str, torch.dtype, torch.device))


def patch_frozen_module(module: nn.Module, amp_dtype: torch.dtype | None = None) -> None:
    """Run ``module.forward`` without autograd while nothing in it or in its inputs needs a gradient.

    ``amp_dtype`` runs the tower under autocast (a frozen fp32 tower still drives flash-attention
    kernels that reject fp32); ``None`` leaves the dtype untouched.
    """
    if hasattr(module, _ORIGINAL_FORWARD_ATTR):
        return
    setattr(module, _ORIGINAL_FORWARD_ATTR, module.forward)
    use_amp = amp_dtype in (torch.bfloat16, torch.float16)

    @wraps(module.forward)
    def frozen_forward(self, *args, **kwargs):
        requires_grad = torch.is_grad_enabled()
        if requires_grad:
            requires_grad = any(parameter.requires_grad for parameter in self.parameters()) or _needs_input_grad(
                (args, kwargs))
        amp_ctx = (
            torch.autocast(device_type=next(self.parameters()).device.type, dtype=amp_dtype)
            if use_amp else contextlib.nullcontext())
        with torch.set_grad_enabled(requires_grad), amp_ctx:
            return getattr(self, _ORIGINAL_FORWARD_ATTR)(*args, **kwargs)

    module.forward = MethodType(frozen_forward, module)


def visual_prefixes(model_arch: dict) -> list[str]:
    """Return the declared visual module prefixes (vision tower and aligner)."""
    return list(
        dict.fromkeys(prefix for role in ('vision_tower', 'aligner') for prefix in (model_arch.get(role) or [])))


def visual_linear_module_names(model: nn.Module, model_arch: dict) -> list[str]:
    """Linear modules under the declared visual prefixes."""
    prefixes = visual_prefixes(model_arch)
    if not prefixes:
        return []
    from transformers.pytorch_utils import Conv1D

    return [
        name for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, Conv1D)) and any(name == prefix or name.startswith(f'{prefix}.')
                                                           for prefix in prefixes)
    ]


def lora_excludes_for_language_model_only(model: nn.Module, model_arch: dict, target_modules) -> list[str] | None:
    """Exclusions that keep ``language_model_only`` LoRA slots off the visual path.

    ``all-linear`` gets the exact visual linear names excluded. Explicit targets that still
    match the visual path are rejected instead of silently training a frozen tower.
    """
    visual = visual_linear_module_names(model, model_arch)
    if not visual or not target_modules:
        return None
    all_linear = target_modules == 'all-linear' or (isinstance(target_modules,
                                                               (list, tuple, set)) and 'all-linear' in target_modules)
    if all_linear:
        return visual
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists

    probe = LoraConfig(r=1, target_modules=target_modules)
    matched = [name for name in visual if check_target_module_exists(probe, name)]
    if matched:
        raise ValueError('language_model_only=True does not allow vision target_modules: '
                         f'{sorted(matched)[:4]}. Use all-linear (the visual path is excluded automatically) '
                         'or a language-only target list.')
    return None


def mark_language_model_only(model: nn.Module, model_arch: dict) -> list[str]:
    """Validate and mark the visual path for the ``language_model_only`` opt-in.

    Freezing and no-autograd patching stay on the existing ``freeze_parameters`` path; this
    helper only validates that the declared tower prefixes exist and sets the marker read by
    the text-only template skip.

    Returns:
        The resolved visual prefixes.
    """
    prefixes: list[str] = []
    for prefix in visual_prefixes(model_arch):
        module = deep_getattr(model, prefix)
        if not isinstance(module, nn.Module):
            continue
        prefixes.append(prefix)
        # The template receives the visual module itself, not the host wrapper.
        setattr(module, LANGUAGE_MODEL_ONLY_FLAG, True)

    if not prefixes:
        # A declared-but-missing prefix is tolerated: a text-only checkpoint may carry a
        # multimodal model_arch. A model that really carries a tower under an empty
        # declaration is different: the opt-in would silently leave it trainable.
        remaining = [
            name for name, _ in model.named_modules() if name.rsplit('.', 1)[-1].lower() in VISION_MODULE_NAME_HINTS
        ]
        if remaining:
            raise ValueError('language_model_only=True needs model_arch to name the vision tower: no '
                             f'vision_tower/aligner prefix was declared, but the model carries '
                             f'{sorted(remaining)[:4]}. Pass model_arch={{"vision_tower": [...], '
                             '"aligner": [...]}}, or drop language_model_only.')
        logger.info_once(
            'language_model_only: the checkpoint carries no vision tower/aligner (text-only), nothing to freeze')
    else:
        logger.info_once('language_model_only: vision modules: %s', ', '.join(prefixes))

    setattr(model, LANGUAGE_MODEL_ONLY_FLAG, True)
    return prefixes

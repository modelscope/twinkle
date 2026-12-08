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


def freeze_visual_modules(model: nn.Module, model_arch: dict, *, amp_dtype: torch.dtype | None = None) -> list[str]:
    """Freeze and mark the visual path for the ``language_model_only`` opt-in.

    The tower is kept (so full checkpoints and the multimodal template stay valid) but no
    parameter in ``vision_tower`` / ``aligner`` may train. The marker lets the template skip
    the text-only dummy forward; ``patch_frozen_module`` also keeps an image forward out of
    autograd when the tower has nothing trainable.

    Args:
        model: The loaded HF model.
        model_arch: Normalized role mapping with ``vision_tower`` / ``aligner`` prefix lists.
        amp_dtype: Optional autocast dtype for a frozen fp32 tower.

    Returns:
        The prefixes that were frozen.
    """
    prefixes: list[str] = []
    for role in ('vision_tower', 'aligner'):
        for prefix in model_arch.get(role) or []:
            module = deep_getattr(model, prefix)
            if not isinstance(module, nn.Module):
                continue
            prefixes.append(prefix)
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            # The template receives the visual module itself, not the host wrapper.
            setattr(module, LANGUAGE_MODEL_ONLY_FLAG, True)
            first_parameter = next(module.parameters(), None)
            if first_parameter is not None and first_parameter.device.type != 'meta':
                patch_frozen_module(module, amp_dtype=amp_dtype)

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
        logger.info_once('language_model_only: froze vision modules: %s', ', '.join(prefixes))

    setattr(model, LANGUAGE_MODEL_ONLY_FLAG, True)
    return prefixes

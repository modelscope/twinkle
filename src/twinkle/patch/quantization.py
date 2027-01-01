# Copyright (c) ModelScope Contributors. All rights reserved.
"""transformers loading compat for quantized checkpoints, keyed on the config's ``quant_method``.

Both helpers are idempotent (a module-level guard on the patched attribute) and read the method off
``config.quantization_config`` in either spelling (a dict on older configs, an object on newer ones).
"""
from functools import wraps


def quant_method_of(config) -> str:
    quantization = getattr(config, 'quantization_config', None)
    if isinstance(quantization, dict):
        return quantization.get('quant_method')
    return getattr(quantization, 'quant_method', None)


def apply_awq_compat(config) -> None:
    if quant_method_of(config) != 'awq':
        return
    from packaging.version import Version
    from transformers import __version__

    if Version(__version__) < Version('4.50'):
        return
    try:
        from transformers.quantizers.base import get_keys_to_not_convert
    except ImportError:
        from transformers.integrations import get_keys_to_not_convert
    from transformers.quantizers.quantizer_awq import AwqQuantizer

    original = AwqQuantizer._process_model_before_weight_loading
    if getattr(original, '_twinkle_awq_compat', False):
        return

    @wraps(original)
    def process(self, model, *args, **kwargs):
        excluded = self.quantization_config.modules_to_not_convert
        if excluded is not None:
            self.quantization_config.modules_to_not_convert = list(
                dict.fromkeys([*excluded, *get_keys_to_not_convert(model)]))
        return original(self, model, *args, **kwargs)

    process._twinkle_awq_compat = True
    AwqQuantizer._process_model_before_weight_loading = process


def apply_fp8_compat(config) -> None:
    """Keep ``replace_with_fp8_linear`` off the descendants of a fused ``.experts`` module.

    It iterates ``model.named_modules()`` lazily; swapping an ``.experts`` module for the fused
    ``FP8Experts`` removes its integer-indexed children, yet the generator still yields the stale
    ``experts.<i>`` names and ``set_submodule`` raises ``FP8Experts has no attribute `0'``. The fused
    module already covers every expert, so its descendants are skipped from the iteration (rather
    than growing ``modules_to_not_convert``, which ``should_convert_module`` regex-scans per module).
    """
    if quant_method_of(config) != 'fp8':
        return
    try:
        import transformers.integrations.finegrained_fp8 as fp8_module
    except ImportError:
        return
    original = fp8_module.replace_with_fp8_linear
    if getattr(original, '_twinkle_fused_experts_guard', False):
        return

    @wraps(original)
    def replace_with_fp8_linear(model, modules_to_not_convert=None, quantization_config=None, pre_quantized=False):
        fused_prefixes = tuple(n + '.' for n, _ in model.named_modules() if n.endswith('.experts'))
        if not fused_prefixes:
            return original(model, modules_to_not_convert, quantization_config, pre_quantized)
        orig_named_modules = model.named_modules

        def filtered_named_modules(*args, **kwargs):
            for name, module in orig_named_modules(*args, **kwargs):
                if not name.startswith(fused_prefixes):
                    yield name, module

        model.named_modules = filtered_named_modules
        try:
            return original(model, modules_to_not_convert, quantization_config, pre_quantized)
        finally:
            model.named_modules = orig_named_modules

    replace_with_fp8_linear._twinkle_fused_experts_guard = True
    fp8_module.replace_with_fp8_linear = replace_with_fp8_linear

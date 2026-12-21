# Copyright (c) ModelScope Contributors. All rights reserved.
"""Refit support for vLLM's ``Fp8LinearMethod`` / ``Fp8MoEMethod``: carry parameter subclass metadata
across rebuilds, and stage checkpoint-layout buffers so kernel post-processing can fold results back
into the storage a CUDA graph captured. refer: verl (``verl/utils/vllm/vllm_fp8_utils.py``)."""
import contextlib
import importlib
import inspect
import math
import torch
from typing import Dict, List, Optional
from unittest.mock import patch

from twinkle import get_logger

logger = get_logger()

_FP8_PRISTINE_ATTR = '_swift_fp8_pristine'
_FP8_LIVE_ATTR = '_swift_fp8_live_params'

# ``Fp8LinearMethod`` owns the first group, ``Fp8MoEMethod`` the second; the MoE scale is named
# ``*_scale_inv`` under block quant and ``*_scale`` otherwise, so both spellings are listed.
_FP8_LINEAR_PARAM_NAMES = ('weight', 'weight_scale_inv', 'weight_scale')
_FP8_MOE_PARAM_NAMES = (
    'w13_weight',
    'w2_weight',
    'w13_weight_scale_inv',
    'w2_weight_scale_inv',
    'w13_weight_scale',
    'w2_weight_scale',
)
_FP8_REFIT_PARAM_NAMES = (*_FP8_LINEAR_PARAM_NAMES, *_FP8_MOE_PARAM_NAMES)


def _iter_transferable_param_attrs(src_param):
    """Yield the attributes worth moving onto a rebuilt parameter.

    Methods bound to a tensor are excluded: copying one lands a method whose ``self`` is a stale
    tensor that shadows the class, so later loads write into the wrong storage. ``weight_loader``
    is bound to the layer, so it survives.
    """
    base_param_attrs = dir(torch.nn.Parameter)
    for attr in dir(src_param):
        if attr in base_param_attrs or attr.startswith('__'):
            continue
        try:
            value = getattr(src_param, attr)
        except AttributeError:
            continue
        if inspect.ismethod(value) and isinstance(value.__self__, torch.Tensor):
            continue
        yield attr, value


def copy_param_subclass_attrs(dst_param, src_param):
    """Carry vLLM's parameter metadata (``output_dim``, ``weight_loader``, tp state, ...) across a
    parameter rebuild, or the next refit will not know how to shard the incoming weight."""
    if src_param is None:
        return

    for attr, value in _iter_transferable_param_attrs(src_param):
        try:
            setattr(dst_param, attr, value)
        except AttributeError:
            pass

    subclass_type = getattr(src_param, 'subclass_type', type(src_param))
    if subclass_type is not torch.nn.Parameter:
        dst_param.subclass_type = subclass_type


def _fold_into_live_param(layer, param_name: str, param: torch.nn.Parameter, new_data) -> None:
    """Move post-processing output into the storage the CUDA graph captured."""
    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    if new_data.shape != param.shape or new_data.dtype != param.dtype:
        raise RuntimeError(f'FP8 refit re-derived {param_name} as {tuple(new_data.shape)}/{new_data.dtype}, '
                           f'but the live parameter is {tuple(param.shape)}/{param.dtype}; '
                           'its storage cannot be updated in place.')
    if new_data.data_ptr() != param.data_ptr():
        param.data.copy_(new_data)
    setattr(layer, param_name, param)


def replace_parameter_preserve_subclass(layer: torch.nn.Module,
                                        param_name: str,
                                        new_data: Optional[torch.Tensor],
                                        prefer_copy: bool = False) -> None:
    """Stand-in for vLLM's ``replace_parameter`` inside the fp8 quant module.

    For a staged layer, folds the result into the live parameter and reinstates it immediately:
    the MoE kernel setup caches tensor references, so a later swap would leave the kernel pointing
    at the staging buffers.
    """
    live = getattr(layer, _FP8_LIVE_ATTR, None) or {}
    param = live.get(param_name)
    if param is not None and new_data is not None:
        _fold_into_live_param(layer, param_name, param, new_data)
        del live[param_name]
        return

    if new_data is None:
        setattr(layer, param_name, None)
        return

    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    old_param = getattr(layer, param_name, None)
    param = torch.nn.Parameter(new_data, requires_grad=False)
    copy_param_subclass_attrs(param, old_param)
    setattr(layer, param_name, param)


def _restore_layer_param_subclass_attrs(layer: torch.nn.Module, old_params: Dict[str, torch.nn.Parameter]) -> None:
    for name, old_param in old_params.items():
        new_param = getattr(layer, name, None)
        if isinstance(new_param, torch.nn.Parameter):
            copy_param_subclass_attrs(new_param, old_param)


def _record_pristine_fp8_layout(layer, params) -> None:
    """Remember the checkpoint layout of a layer's FP8 weights and scales, to rebuild the original
    buffers before each reload. Only the layout is recorded, never a tensor: this runs inside the
    memory pool vLLM discards across a sleep, so a kept buffer would not survive anyway."""
    if hasattr(layer, _FP8_PRISTINE_ATTR):
        return

    pristine = {}
    for name in _FP8_REFIT_PARAM_NAMES:
        param = params.get(name)
        if not isinstance(param, torch.nn.Parameter):
            continue
        pristine[name] = (tuple(param.shape), param.dtype)

    if pristine:
        setattr(layer, _FP8_PRISTINE_ATTR, pristine)


def _record_post_process_fp8_layout(layer) -> None:
    """Record FP8 params that only APPEAR during post-processing (online quant creates the scales
    there); their post-process layout IS the reload layout. Entries recorded pre-process are never
    overwritten."""
    pristine = getattr(layer, _FP8_PRISTINE_ATTR, None)
    if pristine is None:
        return
    for name in _FP8_REFIT_PARAM_NAMES:
        if name in pristine:
            continue
        param = getattr(layer, name, None)
        if isinstance(param, torch.nn.Parameter):
            pristine[name] = (tuple(param.shape), param.dtype)


def _layer_needs_fp8_staging(layer, pristine) -> bool:
    for name, (shape, dtype) in pristine.items():
        param = getattr(layer, name, None)
        if isinstance(param, torch.nn.Parameter) and (tuple(param.shape) != shape or param.dtype != dtype):
            return True
    return False


def _fp8_staging_data(param: torch.nn.Parameter, shape, dtype) -> torch.Tensor:
    """Checkpoint-layout tensor that ``load_weights`` can write into.

    Reuses the live storage when the kernel transform only reshaped it (CUDA graph pointers stay
    valid). A fresh buffer is filled with 0xFF -- NaN in every dtype staged here -- so an unwritten
    buffer blows up on the first forward instead of being repacked into the live weights.
    """
    if param.dtype == dtype and param.numel() == math.prod(shape):
        return param.data.reshape(shape)
    staging = torch.empty(shape, dtype=dtype, device=param.device)
    staging.view(torch.uint8).fill_(0xFF)
    return staging


def stage_fp8_params_for_loading(model, only_modules: Optional[List[str]] = None) -> List[torch.nn.Module]:
    """Expose checkpoint-layout buffers so ``load_weights`` can write into them.

    Live parameters are set aside and reinstated by ``process_fp8_weights_after_loading``. No storage
    the CUDA graph captured is reallocated, and no forward pass may run between the two calls.

    ``only_modules`` restricts staging to layers whose last name component is one of the listed
    leaf modules (e.g. a LoRA delta sync that only rewrites the adapter's target projections).
    Every other layer stays live, which is what a partial refit wants: it keeps a full second copy
    of the checkpoint-layout weights off the device, and those layers are never written.
    """
    staged_layers = []
    allow = {name for name in (only_modules or ()) if name}
    names = {id(module): name for name, module in model.named_modules()} if allow else {}
    for layer in model.modules():
        pristine = getattr(layer, _FP8_PRISTINE_ATTR, None)
        # A layer left in checkpoint layout (its kernel did not repack, e.g. a
        # Triton or vLLM-CUTLASS MoE backend) already loads as-is.
        if not pristine or not _layer_needs_fp8_staging(layer, pristine):
            continue
        if allow:
            name = names.get(id(layer), '')
            if name.rsplit('.', 1)[-1] not in allow:
                continue

        live = {}
        for param_name, (shape, dtype) in pristine.items():
            param = getattr(layer, param_name, None)
            if not isinstance(param, torch.nn.Parameter):
                continue
            live[param_name] = param
            staged = torch.nn.Parameter(_fp8_staging_data(param, shape, dtype), requires_grad=False)
            copy_param_subclass_attrs(staged, param)
            setattr(layer, param_name, staged)

        setattr(layer, _FP8_LIVE_ATTR, live)
        staged_layers.append(layer)

    # A zero here means no layer ever recorded a pristine layout, so the
    # post-processing hook never ran and the refit is unprotected.
    logger.info(f'Staged {len(staged_layers)} FP8 layers for refit.')
    return staged_layers


def process_fp8_weights_after_loading(layers, model=None, loaded_params=None) -> None:
    """Re-derive the inference layout in place and reinstate the live params.

    ``loaded_params`` names what ``load_weights`` actually wrote: a staged layer absent from it must
    be restored, not re-derived (its staged view misreads packed scale bytes and would produce NaN).
    ``None`` keeps the previous unconditional behaviour.
    """
    layer_prefix = {}
    if loaded_params is not None and model is not None:
        layer_prefix = {id(module): name for name, module in model.named_modules()}

    for layer in layers:
        live = getattr(layer, _FP8_LIVE_ATTR, None) or {}

        if loaded_params is not None:
            prefix = layer_prefix.get(id(layer))
            touched = prefix is not None and any(f'{prefix}.{name}' in loaded_params for name in live)
            if not touched:
                # Nothing was written here, so the staged buffers hold misread bytes.
                for name, param in live.items():
                    setattr(layer, name, param)
                if hasattr(layer, _FP8_LIVE_ATTR):
                    delattr(layer, _FP8_LIVE_ATTR)
                continue

        quant_method = getattr(layer, 'quant_method', None)
        process = getattr(quant_method, 'process_weights_after_loading', None)
        if process is not None:
            # Online quant methods guard duplicate processing with this flag; a refit IS an
            # intentional re-process, so clear it like vLLM's own layerwise reload does.
            if hasattr(layer, '_already_called_process_weights_after_loading'):
                delattr(layer, '_already_called_process_weights_after_loading')
            process(layer)

        # What remains in ``live`` was rewritten by a kernel that imported ``replace_parameter``
        # into its own module, out of reach of the patch; fold it back here.
        for name, param in list(live.items()):
            _fold_into_live_param(layer, name, param, getattr(layer, name))

        if hasattr(layer, _FP8_LIVE_ATTR):
            delattr(layer, _FP8_LIVE_ATTR)


def _make_process_weights_after_loading_wrapper(
    original_fn, replace_param_modules=('vllm.model_executor.layers.quantization.fp8', )):
    """Wrap a quant method's post-load hook so a later refit can restore the checkpoint layout.

    ``replace_param_modules`` must list every namespace whose ``replace_parameter`` the hook may
    call (online FP8 methods import it into their own module); an unpatched call drops both the
    loader metadata and the CUDA graph's pointer.
    """

    def _patched_process_weights_after_loading(self, layer) -> None:
        old_params = dict(layer.named_parameters(recurse=False))
        _record_pristine_fp8_layout(layer, old_params)
        with contextlib.ExitStack() as stack:
            for module_path in replace_param_modules:
                stack.enter_context(patch(f'{module_path}.replace_parameter', replace_parameter_preserve_subclass))
            original_fn(self, layer)
        _restore_layer_param_subclass_attrs(layer, old_params)
        _record_post_process_fp8_layout(layer)

    return _patched_process_weights_after_loading


def _process_weights_after_loading_for_vllm14(self, layer) -> None:
    """Linear post-load for vLLM 0.18-0.19: same transformation as upstream, but without creating new
    ``Parameter`` objects that would drop the ``weight_loader`` attribute the refit needs."""
    from torch.nn import Parameter
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (maybe_post_process_fp8_weight_block,
                                                                         process_fp8_weight_block_strategy)
    from vllm.model_executor.parameter import BlockQuantScaleParameter, ModelWeightParameter

    assert self.block_quant and self.quant_config.is_checkpoint_fp8_serialized
    assert self.quant_config.activation_scheme == 'dynamic'

    def _create_param_from_subclass_attributes(custom_param):
        param = Parameter(custom_param.data, requires_grad=False)
        copy_param_subclass_attrs(param, custom_param)
        return param

    weight, weight_scale_inv = process_fp8_weight_block_strategy(layer.weight, layer.weight_scale_inv)

    layer.weight = _create_param_from_subclass_attributes(
        ModelWeightParameter(
            data=weight.data,
            output_dim=0,
            input_dim=1,
            weight_loader=layer.weight.weight_loader,
        ))
    layer.weight_scale_inv = _create_param_from_subclass_attributes(
        BlockQuantScaleParameter(
            data=weight_scale_inv.data,
            output_dim=0,
            input_dim=1,
            weight_loader=layer.weight_scale_inv.weight_loader,
        ))

    # apply() still accesses layer.input_scale even though create_weights no longer registers it
    # for dynamic activation; ensure the attribute exists.
    if not hasattr(layer, 'input_scale'):
        layer.input_scale = None

    maybe_post_process_fp8_weight_block(layer)


def _build_online_fp8_patchers(wrap) -> list:
    """Patchers for vLLM's ONLINE FP8 quant methods: a bf16 checkpoint under ``Fp8Config`` may be
    quantized by these instead of the offline classes, so they need the same pristine-layout
    recording. Empty on vLLM builds without the online module."""
    try:
        from vllm.model_executor.layers.quantization.online import fp8 as online_fp8
    except ImportError:
        return []

    module_path = 'vllm.model_executor.layers.quantization.online.fp8'
    replace_param_modules = ('vllm.model_executor.layers.quantization.fp8', module_path)
    patchers = []
    for cls_name in (
            'Fp8PerTensorOnlineLinearMethod',
            'Fp8PerBlockOnlineLinearMethod',
            'Fp8PtpcOnlineLinearMethod',
            'Fp8PerTensorOnlineMoEMethod',
            'Fp8PerBlockOnlineMoEMethod',
            'Fp8PtpcOnlineMoEMethod',
    ):
        cls = getattr(online_fp8, cls_name, None)
        if cls is None:
            continue
        patchers.append(
            patch(f'{module_path}.{cls_name}.process_weights_after_loading',
                  wrap(cls.process_weights_after_loading, replace_param_modules)))
    return patchers


def _build_modelopt_linear_patchers(wrap) -> list:
    """Patchers for vLLM's ModelOpt MXFP8 linear method (DeepSeek-V4.1 dense linears)."""
    try:
        from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod  # lazy: optional vLLM
    except ImportError:
        return []
    replace_param_modules = []
    for module_path in (
            'vllm.model_executor.layers.quantization.modelopt',
            'vllm.model_executor.kernels.linear.mxfp8.flashinfer',
            'vllm.model_executor.kernels.linear.mxfp8.pytorch',
            'vllm.model_executor.kernels.linear.mxfp8.b12x',
            'vllm.model_executor.layers.quantization.utils.marlin_utils_fp8',
    ):
        try:
            module = importlib.import_module(module_path)
        except Exception:
            continue
        if hasattr(module, 'replace_parameter'):
            replace_param_modules.append(module_path)
    if not replace_param_modules:
        return []
    return [
        patch('vllm.model_executor.layers.quantization.modelopt.ModelOptLinearMethod.process_weights_after_loading',
              wrap(ModelOptLinearMethod.process_weights_after_loading, tuple(replace_param_modules)))
    ]


def build_fp8_method_patchers(vllm_ge_020: bool) -> list:
    """Patchers that make the FP8 quant methods survive a refit, not yet started.

    The caller owns starting and tracking them so all patch lifetime lives in one
    place.
    """
    linear_path = 'vllm.model_executor.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading'
    moe_path = 'vllm.model_executor.layers.quantization.fp8.Fp8MoEMethod.process_weights_after_loading'

    # Newer vLLM removed maybe_post_process_fp8_weight_block: keep its native transformation logic
    # but preserve parameter subclass metadata for RL weight reloads.
    if vllm_ge_020:
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod

        wrap = _make_process_weights_after_loading_wrapper
        return [
            patch(linear_path, wrap(Fp8LinearMethod.process_weights_after_loading)),
            patch(moe_path, wrap(Fp8MoEMethod.process_weights_after_loading)),
        ] + _build_online_fp8_patchers(wrap) + _build_modelopt_linear_patchers(wrap)

    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    return [
        patch(linear_path, _process_weights_after_loading_for_vllm14),
        patch(moe_path, _make_process_weights_after_loading_wrapper(Fp8MoEMethod.process_weights_after_loading)),
    ] + _build_online_fp8_patchers(_make_process_weights_after_loading_wrapper)

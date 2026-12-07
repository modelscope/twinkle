# Copyright (c) ModelScope Contributors. All rights reserved.
"""Quantization-aware weight sync: quantize the BF16 trainer stream on the fly for a quantized rollout
engine. All vLLM imports are lazy, so importing this package costs nothing when vLLM is absent."""
from .checks import check_quantized_weight_sync
from .fp8_kernel import FP8_MAX, FP8_MIN, is_triton_available, scaled_fp8_blockwise, scaled_fp8_per_tensor
from .manager import (
                      apply_vllm_quant_patches,
                      get_module_from_param_name,
                      is_fp8_weight,
                      is_quantized_sync_model,
                      load_quanted_weights,
                      prepare_quanted_weights_for_loading,
                      process_quanted_weights_after_loading,
                      quant_weights,
)
from .mxfp4_kernel import dequantize_mxfp4_e2m1, quantize_mxfp4_e2m1
from .requantize import requantize_checkpoint
from .vllm_fp8 import copy_param_subclass_attrs, process_fp8_weights_after_loading, stage_fp8_params_for_loading
from .vllm_mxfp4 import (
                      check_mxfp4_experts_are_syncable,
                      has_mxfp4_experts,
                      is_deepseek_v4_model,
                      iter_deepseek_v4_weights,
                      process_mxfp4_moe_weights_after_loading,
                      stage_mxfp4_moe_params_for_loading,
                      trainable_mxfp4_expert_modules,
)

#: The engine-arg value that installs :class:`QuantSyncWorkerExtension`; kept as a
#: string so building a sampler never imports twinkle's worker extension eagerly.
QUANT_SYNC_WORKER_EXTENSION = f'{__name__}.worker_extension.QuantSyncWorkerExtension'

__all__ = [
    'FP8_MAX',
    'FP8_MIN',
    'QUANT_SYNC_WORKER_EXTENSION',
    'apply_vllm_quant_patches',
    'check_mxfp4_experts_are_syncable',
    'check_quantized_weight_sync',
    'copy_param_subclass_attrs',
    'dequantize_mxfp4_e2m1',
    'get_module_from_param_name',
    'has_mxfp4_experts',
    'is_deepseek_v4_model',
    'is_fp8_weight',
    'is_quantized_sync_model',
    'is_triton_available',
    'iter_deepseek_v4_weights',
    'load_quanted_weights',
    'prepare_quanted_weights_for_loading',
    'process_fp8_weights_after_loading',
    'process_mxfp4_moe_weights_after_loading',
    'process_quanted_weights_after_loading',
    'quant_weights',
    'quantize_mxfp4_e2m1',
    'requantize_checkpoint',
    'scaled_fp8_blockwise',
    'scaled_fp8_per_tensor',
    'stage_fp8_params_for_loading',
    'stage_mxfp4_moe_params_for_loading',
    'trainable_mxfp4_expert_modules',
]

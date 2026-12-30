# Copyright (c) ModelScope Contributors. All rights reserved.
# code borrowed from verl.utils.vllm.utils.py
import torch
from dataclasses import field
from typing import Dict, Optional

from twinkle.utils import Platform
from .base import Patch

try:
    from vllm.lora.request import LoRARequest
    try:
        from vllm.lora.request import _TensorLoRARequest as NativeTensorLoRARequest
    except ImportError:
        NativeTensorLoRARequest = None
except (ModuleNotFoundError, ImportError):
    LoRARequest = object
    NativeTensorLoRARequest = None


class TensorLoRARequest(LoRARequest):
    peft_config: dict = field(default=None)
    lora_tensors: dict = field(default=None)
    lora_embeddings: Optional[Dict[str, torch.Tensor]] = None

    @property
    def config(self):
        return self.peft_config

    @property
    def embeddings(self):
        return self.lora_embeddings


def is_3d_lora_weight(peft_config: dict) -> bool:
    """Whether the adapter's LoRA tensors are 3-D: a fused MoE mount (``moe_lora_fused``) or any
    parameter-targeted mount (``target_parameters``, the fused expert projections) stores one matrix per
    fused branch. vLLM's native worker stamps the request's flag from here, and a 3-D adapter loaded through
    the 2-D wrapper skips the 3-D -> 2-D conversion."""
    return bool(peft_config.get('moe_lora_fused', False)) or bool(peft_config.get('target_parameters'))


def make_tensor_lora_request(*, lora_name: str, lora_int_id: int, lora_path: str, peft_config: dict, lora_tensors: dict,
                             **kwargs):
    """Build an in-memory adapter request, using vLLM's native private class when available."""
    if NativeTensorLoRARequest is not None:
        return NativeTensorLoRARequest(
            lora_name=lora_name,
            lora_int_id=lora_int_id,
            lora_path=lora_path,
            _peft_config=peft_config,
            _lora_tensors=lora_tensors,
            **kwargs,
        )
    return TensorLoRARequest(
        lora_name=lora_name,
        lora_int_id=lora_int_id,
        lora_path=lora_path,
        peft_config=peft_config,
        lora_tensors=lora_tensors,
        **kwargs,
    )


class VLLMLoraWeights(Patch):

    def __call__(self, sampler, **kwargs):
        # On Ascend, keep the legacy layout override only for non-mixed LoRA workers.
        lora_config = kwargs.get('lora_config')
        legacy_worker = lora_config is not None and not getattr(lora_config, 'enable_mixed_moe_lora_format', False)
        if Platform.device_prefix() != 'npu' or legacy_worker:
            from twinkle.patch.vllm_moe_loader import patch_qwen35_moe_is_3d_moe_weight_false
            patch_qwen35_moe_is_3d_moe_weight_false()

        _sampler_ref = sampler

        def _get_tokenizer():
            """Get tokenizer lazily from sampler's template."""
            if _sampler_ref and _sampler_ref.template is not None:
                return _sampler_ref.template.tokenizer
            return None

        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
        try:
            from vllm.lora.models import LoRAModel
        except ImportError:
            # LoRAModel moved to vllm.lora.lora_model in vllm >= 0.13.
            from vllm.lora.lora_model import LoRAModel
        from vllm.lora.utils import get_adapter_absolute_path

        try:
            from vllm.transformers_utils.tokenizer_group import TokenizerGroup
        except ImportError:
            # TokenizerGroup removed in newer vllm versions.
            TokenizerGroup = None

        def patched_load_adapter(self: LRUCacheWorkerLoRAManager, lora_request: TensorLoRARequest) -> LoRAModel:
            """Load a LoRA adapter from in-memory tensors (TensorLoRARequest) or a local path.

            Adapted from verl.utils.vllm.utils.py: vLLM natively only loads adapters from file paths.
            """
            try:
                supported_lora_modules = self._adapter_manager.supported_lora_modules
                packed_modules_mapping = self._adapter_manager.packed_modules_mapping
                expected_lora_modules: list[str] = []
                for module in supported_lora_modules:
                    if module in packed_modules_mapping:
                        expected_lora_modules.extend(packed_modules_mapping[module])
                    else:
                        expected_lora_modules.append(module)
                    # Upstream keeps "experts" itself alongside its packed projections; dropping it
                    # makes a fused MoE adapter report unexpected modules.
                    if module == 'experts':
                        expected_lora_modules.append(module)
                expected_lora_modules = list(set(expected_lora_modules))
                lora_tensors = None
                from vllm.lora.peft_helper import PEFTHelper
                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = lora_request.peft_config
                    lora_tensors = lora_request.lora_tensors
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)
                    peft_helper = PEFTHelper.from_local_dir(lora_path, self.max_position_embeddings)
                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)
                # Keep only renames from hf_to_vllm_mapper so constituent names survive for LoRA
                # packing; base-weight stacking maps would overwrite adapters.
                model = self._adapter_manager.model
                hf_to_vllm_mapper = getattr(model, 'hf_to_vllm_mapper', None)
                if hf_to_vllm_mapper is not None:
                    if hasattr(hf_to_vllm_mapper, 'get_rename_mapper'):
                        hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()
                    elif hasattr(hf_to_vllm_mapper, 'get_unstacked_mapper'):
                        # Compatibility with vLLM versions using the previous API.
                        hf_to_vllm_mapper = hf_to_vllm_mapper.get_unstacked_mapper()

                lora_request_kwargs = {
                    'peft_helper': peft_helper,
                    'lora_model_id': lora_request.lora_int_id,
                    'device': 'cpu',
                    'dtype': self.lora_config.lora_dtype,
                    'weights_mapper': hf_to_vllm_mapper,
                }
                if hasattr(self, 'embedding_padding_modules'):
                    lora_request_kwargs['embedding_modules'] = self.embedding_modules
                    lora_request_kwargs['embedding_padding_modules'] = self.embedding_padding_modules
                else:
                    lora_request_kwargs['model_vocab_size'] = self.vocab_size
                if hasattr(self.lora_config, 'lora_extra_vocab_size'):
                    # lora_extra_vocab_size removed in vllm >= 0.12.
                    lora_request_kwargs['target_embedding_padding'] = (
                        self.vocab_size + self.lora_config.lora_extra_vocab_size)

                if isinstance(lora_request, TensorLoRARequest):
                    lora = self._lora_model_cls.from_lora_tensors(
                        tensors=lora_tensors,
                        **lora_request_kwargs,
                    )
                else:
                    lora = self._lora_model_cls.from_local_checkpoint(
                        lora_path,
                        expected_lora_modules,
                        **lora_request_kwargs,
                    )
            except Exception as e:
                raise e

            # Native vLLM stamps the request's MoE layout onto the model (lora/worker_manager.py);
            # without it the 2D wrapper skips 3D->2D conversion and set_lora asserts on a tensor.
            lora.is_3d_lora_weight = getattr(lora_request, 'is_3d_lora_weight', False)

            if hasattr(self.lora_config, 'lora_extra_vocab_size'):
                if lora.extra_vocab_size > self.lora_config.lora_extra_vocab_size:
                    raise ValueError(f'LoRA added vocab size {lora.extra_vocab_size} is greater than '
                                     f'lora_extra_vocab_size {self.lora_config.lora_extra_vocab_size}.')
            return lora

        # Cache the cache-wrapped template tokenizer (keyed by id) so we wrap once, not per request.
        _wrapped_tok_cache: Dict[int, object] = {}

        def _ensure_max_token_id(tokenizer):
            """Wrap raw HF tokenizers so ``max_token_id`` exists.

            vllm's Processor._validate_model_input requires that attr, which only vllm's
            CachedTokenizer wrapper provides; wrap once via get_cached_tokenizer.
            """
            if tokenizer is None or hasattr(tokenizer, 'max_token_id'):
                return tokenizer
            key = id(tokenizer)
            wrapped = _wrapped_tok_cache.get(key)
            if wrapped is None:
                try:
                    from vllm.transformers_utils.tokenizer import get_cached_tokenizer
                    wrapped = get_cached_tokenizer(tokenizer)
                except Exception:
                    wrapped = tokenizer
                _wrapped_tok_cache[key] = wrapped
            return wrapped

        def patched_get_lora_tokenizer(self: TokenizerGroup, lora_request: LoRARequest):
            # Dummy path: use the sampler's tokenizer lazily instead of loading from path.
            tokenizer = _get_tokenizer()
            if tokenizer is None:
                # Fallback to the original method if tokenizer not available
                return self._old_get_lora_tokenizer(lora_request)
            return _ensure_max_token_id(tokenizer)

        if NativeTensorLoRARequest is None and not hasattr(LRUCacheWorkerLoRAManager, '_old_load_adapter'):
            _old_load_adapter = LRUCacheWorkerLoRAManager._load_adapter
            LRUCacheWorkerLoRAManager._load_adapter = patched_load_adapter
            LRUCacheWorkerLoRAManager._old_load_adapter = _old_load_adapter
        if TokenizerGroup is not None and not hasattr(TokenizerGroup, '_old_get_lora_tokenizer'):
            TokenizerGroup._old_get_lora_tokenizer = TokenizerGroup.get_lora_tokenizer
            TokenizerGroup.get_lora_tokenizer = patched_get_lora_tokenizer

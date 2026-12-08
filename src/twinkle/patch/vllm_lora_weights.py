# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import field
from typing import Dict, Optional

from twinkle import requires
from .base import Patch

try:
    from vllm.lora.request import LoRARequest
except (ModuleNotFoundError, ImportError):
    LoRARequest = object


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


class VLLMLoraWeights(Patch):

    def __call__(self, sampler, **kwargs):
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
            # vllm >= 0.13 https://github.com/vllm-project/vllm/pull/30253
            from vllm.lora.lora_model import LoRAModel
        from vllm.lora.utils import get_adapter_absolute_path

        try:
            from vllm.transformers_utils.tokenizer_group import TokenizerGroup
        except ImportError:
            # removed in https://github.com/vllm-project/vllm/pull/24078
            TokenizerGroup = None

        def patched_load_adapter(self: LRUCacheWorkerLoRAManager, lora_request: TensorLoRARequest) -> LoRAModel:
            """
            code borrowed from verl.utils.vllm.utils.py
            based on vllm.lora.worker_manager.WorkerLoRAManager._load_adapter, support load adapter with lora tensors
            Reason:
            VLLM does not support adding LoRA from tensors directly. It only supports adding LoRA via file paths.
            To synchronize the LoRA tensors of the actor model, we need to find a workaround to enable VLLM to
            load memory-based LoRA tensors.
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
                expected_lora_modules = list(set(expected_lora_modules))
                # this is the patch
                lora_tensors = None
                from vllm.lora.peft_helper import PEFTHelper
                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = lora_request.peft_config
                    lora_tensors = lora_request.lora_tensors
                    _raw = [
                        (k, tuple(v.shape))
                        for k, v in sorted(lora_tensors.items())
                        if "layers.0.self_attn" in k
                        and isinstance(v, torch.Tensor)
                    ]
                    print("[MOPD_RAW_LORA_TENSORS]", _raw[:30], flush=True)
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)
                    peft_helper = PEFTHelper.from_local_dir(lora_path, self.max_position_embeddings)
                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)
                # For some models like Qwen2VL, we need to use hf_to_vllm_mapper
                # to ensure correct loading of lora weights. Drop the QKV/MLP fusion
                # substr maps so constituent names (e.g. `q_proj`) survive for the
                # LoRA manager to pack, while keeping genuine renames/prefixes.
                # (align with vllm.lora.worker_manager.WorkerLoRAManager._load_adapter)
                model = self._adapter_manager.model
                hf_to_vllm_mapper = getattr(model, 'hf_to_vllm_mapper', None)
                if hf_to_vllm_mapper is not None and hasattr(hf_to_vllm_mapper, 'orig_to_new_stacked'):
                    from dataclasses import replace as _replace_mapper

                    _stacked_before = dict(hf_to_vllm_mapper.orig_to_new_stacked)

                    # LoRA parser uses _map_name(), which drops shard IDs.
                    # Preserve original q/k/v names so LoRA manager can pack
                    # them correctly through packed_modules_mapping.
                    hf_to_vllm_mapper = _replace_mapper(
                        hf_to_vllm_mapper,
                        orig_to_new_stacked={},
                    )

                    print(
                        "[MOPD_UNSTACKED_MAPPER]",
                        f"before={_stacked_before}",
                        f"after={hf_to_vllm_mapper.orig_to_new_stacked}",
                        flush=True,
                    )

                    for _name in (
                        "model.layers.0.self_attn.q_proj.lora_A.weight",
                        "model.layers.0.self_attn.k_proj.lora_A.weight",
                        "model.layers.0.self_attn.v_proj.lora_A.weight",
                    ):
                        print(
                            "[MOPD_MAP_TEST]",
                            _name,
                            "=>",
                            hf_to_vllm_mapper._map_name(_name),
                            flush=True,
                        )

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
                    # lora_extra_vocab_size is removed in vllm >= 0.12
                    # https://github.com/vllm-project/vllm/issues/23474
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

            _debug_loras = getattr(lora, "loras", None)
            _debug_rows = []
            if isinstance(_debug_loras, dict):
                for _name, _weights in sorted(_debug_loras.items()):
                    if "layers.0.self_attn" in _name:
                        _a = getattr(_weights, "lora_a", None)
                        _b = getattr(_weights, "lora_b", None)
                        _debug_rows.append((
                            _name,
                            tuple(_a.shape) if isinstance(_a, torch.Tensor) else None,
                            tuple(_b.shape) if isinstance(_b, torch.Tensor) else None,
                        ))
            print("[MOPD_LORA_MODEL_KEYS]", _debug_rows, flush=True)

            if hasattr(self.lora_config, 'lora_extra_vocab_size'):
                if lora.extra_vocab_size > self.lora_config.lora_extra_vocab_size:
                    raise ValueError(f'LoRA added vocab size {lora.extra_vocab_size} is greater than '
                                     f'lora_extra_vocab_size {self.lora_config.lora_extra_vocab_size}.')
            return lora

        # Cache the cache-wrapped template tokenizer (keyed by id) so we wrap once, not per request.
        _wrapped_tok_cache: Dict[int, object] = {}

        def _ensure_max_token_id(tokenizer):
            """
            vllm's Processor._validate_model_input reads ``tokenizer.max_token_id``, an attribute
            that only exists on vllm's ``CachedTokenizer`` wrapper. The sampler template tokenizer is
            a RAW HF tokenizer (never passed through vllm's ``get_cached_tokenizer``), so validation
            raises ``AttributeError: ... has no attribute max_token_id``. Wrap it once to add the attr.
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
            # since we pass dummy path, skip get tokenizer from path
            # Use lazy tokenizer access
            tokenizer = _get_tokenizer()
            if tokenizer is None:
                # Fallback to the original method if tokenizer not available
                return self._old_get_lora_tokenizer(lora_request)
            return _ensure_max_token_id(tokenizer)

        if not hasattr(LRUCacheWorkerLoRAManager, '_old_load_adapter'):
            _old_load_adapter = LRUCacheWorkerLoRAManager._load_adapter
            LRUCacheWorkerLoRAManager._load_adapter = patched_load_adapter
            LRUCacheWorkerLoRAManager._old_load_adapter = _old_load_adapter
            if TokenizerGroup is not None:
                TokenizerGroup._old_get_lora_tokenizer = TokenizerGroup.get_lora_tokenizer
                TokenizerGroup.get_lora_tokenizer = patched_get_lora_tokenizer

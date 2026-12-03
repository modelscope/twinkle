# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import os
import types
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import json
import torch

from twinkle import requires
from .base import Patch

try:
    from vllm.lora.request import LoRARequest
except (ModuleNotFoundError, ImportError):
    LoRARequest = object

_TENSOR_LORA_EXTRA_FIELDS = (
    ('load_inplace', bool, False),
    ('is_3d_lora_weight', bool, False),
    ('peft_config', dict | None, None),
    ('lora_tensors', dict | None, None),
    ('lora_embeddings', dict[str, torch.Tensor] | None, None),
)


def _get_peft_config(self):
    return self.peft_config


def _get_lora_embeddings(self):
    return self.lora_embeddings


def _build_tensor_lora_request_cls(base_cls: type) -> type:
    """Create ``TensorLoRARequest`` compatible with msgspec, dataclass, or fallback bases."""
    is_msgspec_struct = hasattr(base_cls, '__struct_fields__')
    is_dc = is_dataclass(base_cls)
    if is_msgspec_struct:
        existing_fields = set(base_cls.__struct_fields__)
    elif is_dc:
        existing_fields = {f.name for f in fields(base_cls)}
    else:
        existing_fields = set()

    def _populate_namespace(ns: dict) -> None:
        annotations = {}
        if not is_msgspec_struct and not is_dc:
            for name, annotation, default in (
                ('lora_name', str, ''),
                ('lora_int_id', int, 0),
                ('lora_path', str, ''),
                ('base_model_name', str | None, None),
            ):
                annotations[name] = annotation
                ns[name] = default
        for name, annotation, default in _TENSOR_LORA_EXTRA_FIELDS:
            if name not in existing_fields:
                annotations[name] = annotation
                ns[name] = default
        ns['__annotations__'] = annotations
        ns['__module__'] = __name__
        ns['config'] = property(_get_peft_config)
        ns['embeddings'] = property(_get_lora_embeddings)

    cls = types.new_class('TensorLoRARequest', (base_cls,), exec_body=_populate_namespace)
    if not is_msgspec_struct:
        cls = dataclass(cls)
    cls.__qualname__ = 'TensorLoRARequest'
    return cls


TensorLoRARequest = _build_tensor_lora_request_cls(LoRARequest)


def infer_is_3d_lora_weight(
    peft_config: Any | None = None,
    lora_tensors: Any | None = None,
    lora_path: str | None = None,
) -> bool:
    """Infer whether a LoRA adapter uses the 3D fused MoE expert weight layout."""
    config = peft_config
    if config is None and lora_path:
        config_path = os.path.join(lora_path, 'adapter_config.json')
        if os.path.exists(config_path):
            try:
                with open(config_path, encoding='utf-8') as f:
                    config = json.load(f)
            except (OSError, ValueError, TypeError):
                config = None

    if config is not None and not isinstance(config, dict) and hasattr(config, 'to_dict'):
        config = config.to_dict()

    if isinstance(config, dict):
        explicit = config.get('is_3d_lora_weight')
        if isinstance(explicit, bool):
            return explicit
        target_parameters = config.get('target_parameters')
        if isinstance(target_parameters, str):
            target_parameters = [target_parameters]
        if isinstance(target_parameters, (list, tuple, set)):
            if any(isinstance(target, str) and 'experts' in target for target in target_parameters):
                return True

    if lora_tensors is not None:
        items = lora_tensors.items() if isinstance(lora_tensors, dict) else lora_tensors
        for name, tensor in items:
            if not isinstance(name, str):
                continue
            if 'experts.base_layer.lora_' in name:
                return True
            if 'experts' in name and getattr(tensor, 'ndim', None) == 3:
                return True

    return False


def _filter_accepted_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Return only keyword arguments accepted by *fn*'s signature."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return {key: value for key, value in candidates.items() if key in params or (accepts_var_kw and value is not None)}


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
                    if module == 'experts':
                        expected_lora_modules.append(module)
                expected_lora_modules = list(set(expected_lora_modules))
                # this is the patch
                lora_tensors = None
                from vllm.lora.peft_helper import PEFTHelper
                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = dict(lora_request.peft_config)
                    max_position_embeddings = getattr(self, 'max_position_embeddings', None)
                    if max_position_embeddings is not None and 'vllm_max_position_embeddings' not in peft_config:
                        peft_config['vllm_max_position_embeddings'] = max_position_embeddings
                    lora_tensors = lora_request.lora_tensors
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)
                    peft_helper = PEFTHelper.from_local_dir(lora_path, self.max_position_embeddings)
                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)
                # For some models like Qwen2VL and DeepSeek-V4.1, we need to use
                # hf_to_vllm_mapper to ensure correct loading of lora weights. Keep
                # only renames so constituent names (e.g. `q_proj`) survive for the
                # LoRA manager to pack; base-weight stacking maps would overwrite
                # adapters. (align with vllm.lora.worker_manager.WorkerLoRAManager._load_adapter)
                model = self._adapter_manager.model
                hf_to_vllm_mapper = getattr(model, 'hf_to_vllm_mapper', None)
                if hf_to_vllm_mapper is not None:
                    if hasattr(hf_to_vllm_mapper, 'get_rename_mapper'):
                        hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()
                    elif hasattr(hf_to_vllm_mapper, 'get_unstacked_mapper'):
                        # Compatibility with vLLM versions using the previous API.
                        hf_to_vllm_mapper = hf_to_vllm_mapper.get_unstacked_mapper()

                lora_skip_prefixes = getattr(model, 'lora_skip_prefixes', None)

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

                moe_ep_spec = getattr(self._adapter_manager, 'moe_ep_load_spec', None)
                if moe_ep_spec is None:
                    moe_ep_spec = getattr(self._adapter_manager, 'moe_ep_spec', None)
                unsupported_lora_modules = getattr(self._adapter_manager, 'unsupported_lora_modules', None)

                if isinstance(lora_request, TensorLoRARequest):
                    optional_kwargs = _filter_accepted_kwargs(
                        self._lora_model_cls.from_lora_tensors,
                        {
                            'skip_prefixes': lora_skip_prefixes,
                            'expected_lora_modules': set(expected_lora_modules),
                            'moe_ep_spec': moe_ep_spec,
                            'unsupported_lora_modules': unsupported_lora_modules,
                        },
                    )
                    lora = self._lora_model_cls.from_lora_tensors(
                        tensors=lora_tensors,
                        **lora_request_kwargs,
                        **optional_kwargs,
                    )
                else:
                    optional_kwargs = _filter_accepted_kwargs(
                        self._lora_model_cls.from_local_checkpoint,
                        {
                            'skip_prefixes': lora_skip_prefixes,
                            'moe_ep_spec': moe_ep_spec,
                            'unsupported_lora_modules': unsupported_lora_modules,
                        },
                    )
                    lora = self._lora_model_cls.from_local_checkpoint(
                        lora_path,
                        expected_lora_modules,
                        **lora_request_kwargs,
                        **optional_kwargs,
                    )

                is_3d_lora_weight = bool(getattr(lora_request, 'is_3d_lora_weight', False))
                try:
                    lora.is_3d_lora_weight = is_3d_lora_weight
                except (AttributeError, TypeError):
                    pass

                # Run upstream post-load adapter validators when present:
                # - vLLM 0.32: _validate_moe_lora_format -> _validate_modules_to_save
                #              -> _validate_token_classification_lora
                # - vLLM 0.34+: _validate_moe_lora_format -> _validate_classification_head_lora
                for validator_name in (
                    '_validate_moe_lora_format',
                    '_validate_modules_to_save',
                    '_validate_token_classification_lora',
                    '_validate_classification_head_lora',
                ):
                    validator = getattr(self._adapter_manager, validator_name, None)
                    if callable(validator):
                        validator(lora)
            except Exception as e:
                raise e

            if hasattr(self.lora_config, 'lora_extra_vocab_size'):
                if lora.extra_vocab_size > self.lora_config.lora_extra_vocab_size:
                    raise ValueError(f'LoRA added vocab size {lora.extra_vocab_size} is greater than '
                                     f'lora_extra_vocab_size {self.lora_config.lora_extra_vocab_size}.')
            return lora

        # Cache the cache-wrapped template tokenizer (keyed by id) so we wrap once, not per request.
        _wrapped_tok_cache: dict[int, object] = {}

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

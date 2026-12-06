# Copyright (c) ModelScope Contributors. All rights reserved.
# code borrowed from verl.utils.vllm.utils.py
import copy
import inspect
import json
import os
import torch
import types
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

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

    cls = types.new_class('TensorLoRARequest', (base_cls, ), exec_body=_populate_namespace)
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


_DEEPSEEK_V41_HF_ATTN_LEAF_RENAMES = (
    ('q_a_proj', 'wq_a'),
    ('q_b_proj', 'wq_b'),
    ('kv_proj', 'wkv'),
    ('o_a_proj', 'wo_a'),
    ('o_b_proj', 'wo_b'),
)
_DEEPSEEK_V41_HF_ATTN_SUBSTR_RENAMES = tuple(
    (f'.self_attn.{src}.', f'.self_attn.{dst}.') for src, dst in _DEEPSEEK_V41_HF_ATTN_LEAF_RENAMES)
_DEEPSEEK_V41_EXTRA_SKIP_PREFIXES = ('vision_tower.', 'multi_modal_projector.')


def _rewrite_deepseek_v41_lora_weight_key(key: str) -> str:
    """Rewrite a HuggingFace DeepSeek-V4.1 PEFT weight key to vLLM-Ascend LLM naming."""
    if key.startswith('base_model.model.model.language_model.'):
        key = 'base_model.model.model.' + key[len('base_model.model.model.language_model.'):]
    elif key.startswith('model.language_model.'):
        key = 'model.' + key[len('model.language_model.'):]
    for src, dst in _DEEPSEEK_V41_HF_ATTN_SUBSTR_RENAMES:
        if src in key:
            key = key.replace(src, dst, 1)
            break
    return key


def _rewrite_deepseek_v41_target_module(entry: str) -> str:
    """Rewrite a single PEFT ``target_modules`` entry to vLLM-Ascend LLM naming."""
    if entry.startswith('base_model.model.model.language_model.'):
        entry = 'base_model.model.model.' + entry[len('base_model.model.model.language_model.'):]
    elif entry.startswith('model.language_model.'):
        entry = 'model.' + entry[len('model.language_model.'):]
    for src, dst in _DEEPSEEK_V41_HF_ATTN_LEAF_RENAMES:
        if entry == src:
            return dst
        if entry.endswith(f'.{src}'):
            return f'{entry[:-len(src)]}{dst}'
    return entry


def export_vllm_ascend_lora_checkpoint(
    src_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
) -> Path:
    """Opt-in export of a HF DeepSeek-V4.1 PEFT checkpoint to vLLM-Ascend key naming.

    Leaves ``src_dir`` untouched and writes a non-destructive copy to ``dst_dir`` with:
    - ``model.language_model.`` rewritten to ``model.`` (including under ``base_model.model.``)
    - attention leaf projections rewritten (``q_a_proj->wq_a``, ``q_b_proj->wq_b``,
      ``kv_proj->wkv``, ``o_a_proj->wo_a``, ``o_b_proj->wo_b``)
    - ``mlp.shared_experts.*``, ``mlp.experts.*``, and ``mlp.experts.base_layer.*`` preserved
    - bit-identical tensor values and original safetensors metadata
    - ``adapter_config.json["target_modules"]`` updated consistently
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_path = Path(src_dir).expanduser().resolve()
    dst_path = Path(dst_dir).expanduser().resolve()
    if src_path == dst_path:
        raise ValueError(
            'dst_dir must be a different directory from src_dir to preserve the standard HF PEFT checkpoint.')

    src_weights = src_path / 'adapter_model.safetensors'
    src_config = src_path / 'adapter_config.json'
    if not src_weights.is_file():
        raise FileNotFoundError(f'Missing adapter_model.safetensors in {src_path}')
    if not src_config.is_file():
        raise FileNotFoundError(f'Missing adapter_config.json in {src_path}')

    renamed_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src_weights), framework='pt', device='cpu') as reader:
        metadata = reader.metadata()
        for src_key in reader.keys():
            dst_key = _rewrite_deepseek_v41_lora_weight_key(src_key)
            if dst_key in renamed_tensors:
                raise ValueError(f'Key collision while exporting vLLM-Ascend LoRA checkpoint: '
                                 f'{src_key!r} maps to duplicate target key {dst_key!r}.')
            renamed_tensors[dst_key] = reader.get_tensor(src_key)

    config_data = json.loads(src_config.read_text(encoding='utf-8'))
    if isinstance(config_data, dict) and 'target_modules' in config_data:
        target_modules = config_data['target_modules']
        if isinstance(target_modules, str):
            config_data['target_modules'] = _rewrite_deepseek_v41_target_module(target_modules)
        elif isinstance(target_modules, list):
            rewritten = [
                _rewrite_deepseek_v41_target_module(item) if isinstance(item, str) else item for item in target_modules
            ]
            config_data['target_modules'] = list(dict.fromkeys(rewritten))

    dst_path.mkdir(parents=True, exist_ok=True)
    save_file(renamed_tensors, str(dst_path / 'adapter_model.safetensors'), metadata=metadata or None)
    (dst_path / 'adapter_config.json').write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return Path(dst_dir)


def _is_deepseek_v41_model(model: Any) -> bool:
    if model is None:
        return False
    if 'DeepseekV41' in type(model).__name__:
        return True
    config = getattr(model, 'config', None)
    return getattr(config, 'model_type', None) == 'deepseek_v41'


def _adapt_deepseek_v41_lora_loading(
    model: Any,
    hf_to_vllm_mapper: Any,
    lora_skip_prefixes: list[str] | tuple[str, ...] | None,
) -> tuple[Any, list[str] | tuple[str, ...] | None]:
    """Bridge HuggingFace ``DeepseekV41ForCausalLM`` LoRA keys onto vLLM-Ascend modules.

    HuggingFace ``DeepseekV41ForCausalLM`` nests decoder layers under
    ``model.language_model.layers.*`` with ``q_a_proj`` / ``q_b_proj`` / ``kv_proj`` /
    ``o_a_proj`` / ``o_b_proj`` attention projections and ``vision_tower`` /
    ``multi_modal_projector`` multimodal branches, whereas vLLM-Ascend's
    ``AscendDeepseekV41ForCausalLM`` registers ``language_model.model.layers.*`` with
    ``wq_a`` / ``wq_b`` / ``wkv`` / ``wo_a`` / ``wo_b`` and ``vision`` / ``aligner``.
    Missing rename rules and skip prefixes are merged non-destructively so raw DeepSeek
    checkpoints and vLLM-Ascend versions that already carry these rules both work.
    """
    if not _is_deepseek_v41_model(model):
        return hf_to_vllm_mapper, lora_skip_prefixes

    adapted_mapper = hf_to_vllm_mapper
    if (adapted_mapper is not None and hasattr(adapted_mapper, 'orig_to_new_prefix')
            and hasattr(adapted_mapper, 'orig_to_new_substr')):
        existing_prefixes = dict(adapted_mapper.orig_to_new_prefix)
        existing_substrs = dict(adapted_mapper.orig_to_new_substr)
        uses_vl_prefix = existing_prefixes.get('model.layers.') == 'language_model.model.layers.'
        layer_target = 'language_model.model.layers.' if uses_vl_prefix else 'model.layers.'
        embed_target = 'language_model.model.embed_tokens.' if uses_vl_prefix else 'model.embed_tokens.'

        extra_prefixes = {
            'model.language_model.layers.': layer_target,
            'language_model.layers.': layer_target,
            'model.language_model.embed_tokens.': embed_target,
        }
        added_prefix = False
        for src, dst in extra_prefixes.items():
            if src not in existing_prefixes:
                existing_prefixes[src] = dst
                added_prefix = True

        added_substr = False
        for src, dst in _DEEPSEEK_V41_HF_ATTN_SUBSTR_RENAMES:
            if src not in existing_substrs:
                existing_substrs[src] = dst
                added_substr = True

        if added_prefix or added_substr:
            if is_dataclass(adapted_mapper):
                adapted_mapper = replace(
                    adapted_mapper,
                    orig_to_new_prefix=existing_prefixes,
                    orig_to_new_substr=existing_substrs,
                )
            else:
                adapted_mapper = copy.copy(adapted_mapper)
                adapted_mapper.orig_to_new_prefix = existing_prefixes
                adapted_mapper.orig_to_new_substr = existing_substrs

    adapted_skip_prefixes = lora_skip_prefixes
    if adapted_skip_prefixes is not None:
        missing_skips = [p for p in _DEEPSEEK_V41_EXTRA_SKIP_PREFIXES if p not in adapted_skip_prefixes]
        if missing_skips:
            adapted_skip_prefixes = [*adapted_skip_prefixes, *missing_skips]

    return adapted_mapper, adapted_skip_prefixes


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
                    if module == 'experts':
                        expected_lora_modules.append(module)
                expected_lora_modules = list(set(expected_lora_modules))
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

                lora_skip_prefixes = getattr(model, 'lora_skip_prefixes', None)
                hf_to_vllm_mapper, lora_skip_prefixes = _adapt_deepseek_v41_lora_loading(
                    model,
                    hf_to_vllm_mapper,
                    lora_skip_prefixes,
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
                    # lora_extra_vocab_size removed in vllm >= 0.12.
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

        if not hasattr(LRUCacheWorkerLoRAManager, '_old_load_adapter'):
            _old_load_adapter = LRUCacheWorkerLoRAManager._load_adapter
            LRUCacheWorkerLoRAManager._load_adapter = patched_load_adapter
            LRUCacheWorkerLoRAManager._old_load_adapter = _old_load_adapter
            if TokenizerGroup is not None:
                TokenizerGroup._old_get_lora_tokenizer = TokenizerGroup.get_lora_tokenizer
                TokenizerGroup.get_lora_tokenizer = patched_get_lora_tokenizer

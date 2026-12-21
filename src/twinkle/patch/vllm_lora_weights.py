# Copyright (c) ModelScope Contributors. All rights reserved.
# code borrowed from verl.utils.vllm.utils.py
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


def _enable_deepseek_v41_vl_lora() -> None:
    """Declare LoRA support on the DeepSeek-V4.1 multimodal entry class.

    ``DeepseekV41LLMForCausalLM`` implements ``SupportsLoRA`` and its packed mapping, but the
    registered wrapper ``DeepseekV41ForCausalLM`` (nvidia/vl_model.py) omits the flag — unlike
    the V4 multimodal entry, which carries it. vLLM checks ``supports_lora`` on the registered
    class, so ``enable_lora`` refuses the checkpoint before the inner language model is reached.
    Mirror the V4 wrapper's attributes; the inner module still does the real LoRA work.

    The registry caches the inspected ``_ModelInfo`` from a subprocess (and on disk), so the
    class flag alone is not enough: also force ``supports_lora`` on that cached info.
    """
    try:
        from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM
    except Exception:
        return
    if not getattr(DeepseekV41ForCausalLM, 'supports_lora', False):
        DeepseekV41ForCausalLM.supports_lora = True
        DeepseekV41ForCausalLM.packed_modules_mapping = {
            'gate_up_proj': ['w1', 'w3'],
            'fused_wqa_wkv': ['wq_a', 'wkv'],
            'fused_wkv_wgate': ['wkv', 'wgate'],
            'wqkv': ['wqkv'],
            'w1': ['w1'],
        }
        DeepseekV41ForCausalLM.embedding_modules = {}
        DeepseekV41ForCausalLM.lora_skip_prefixes = ['language_model.model.mtp.']
    # The worker's LoRA manager checks the full SupportsLoRA protocol on the *instance*; every
    # annotated attribute must exist (the class-flag check only needs the first three).
    DeepseekV41ForCausalLM.is_3d_moe_weight = False
    DeepseekV41ForCausalLM.is_non_gated_moe = False
    if not hasattr(DeepseekV41ForCausalLM, 'lora_manager'):
        DeepseekV41ForCausalLM.lora_manager = None
    try:
        import dataclasses

        from vllm.model_executor.models import registry as vllm_registry
        inspect_cls = vllm_registry._LazyRegisteredModel.inspect_model_cls
        if not getattr(inspect_cls, '_deepseek_v41_lora', False):
            original = inspect_cls

            def inspect_model_cls(self):
                mi = original(self)
                if mi is not None and mi.architecture == 'DeepseekV41ForCausalLM' and not mi.supports_lora:
                    mi = dataclasses.replace(mi, supports_lora=True)
                return mi

            inspect_model_cls._deepseek_v41_lora = True
            vllm_registry._LazyRegisteredModel.inspect_model_cls = inspect_model_cls
        vllm_registry._try_inspect_model_cls.cache_clear()
    except Exception:
        pass


def _dsv41_mega_attn_wq_b_perm(model):
    """Row permutation vLLM applies to attention ``wq_b`` under MegaAttn, or None.

    ``DeepseekV4MegaAttnAttention.__init__`` installs ``q_fused_permutation`` as a
    post-load row gather on each rank's ``wq_b`` base weight. vLLM's LoRA loader
    fills the adapter's ``lora_b`` independently, so without the same gather the
    adapter delta is added to the permuted base output in the wrong layout.
    """
    mega = None
    for module in model.modules():
        if type(module).__name__ == 'DeepseekV4MegaAttnAttention':
            mega = module
            break
    if mega is None:
        return None
    n_local = int(mega.n_local_heads)
    head_dim = int(mega.head_dim)
    wq_b = mega.wq_b
    tp_size = getattr(wq_b, 'tp_size', None)
    if not tp_size:
        tp_size = getattr(getattr(wq_b, 'base_layer', wq_b), 'tp_size', None)
    tp_size = 1 if tp_size is None else int(tp_size)
    try:
        from vllm.models.deepseek_v41.common.ops.fused_layout import q_fused_permutation
        local = q_fused_permutation(n_local, head_dim)
    except Exception:
        chunk = 16
        h = torch.arange(n_local).view(n_local, 1)
        d = torch.arange(head_dim).view(1, head_dim)
        fused = (d // chunk) * (n_local * chunk) + h * chunk + d % chunk
        local = torch.empty(n_local * head_dim, dtype=torch.long)
        local[fused.reshape(-1)] = torch.arange(n_local * head_dim)
    local_out = n_local * head_dim
    return torch.cat([local + r * local_out for r in range(tp_size)])


def _align_dsv41_mega_wq_b_lora(lora, model):
    """Match ``attn.wq_b`` LoRA rows to the base weight's MegaAttn row layout."""
    perm = _dsv41_mega_attn_wq_b_perm(model)
    if perm is None:
        return
    permuted = 0
    for module_name, weights in (getattr(lora, 'loras', None) or {}).items():
        if not module_name.endswith('attn.wq_b'):
            continue
        lora_b = getattr(weights, 'lora_b', None)
        if not torch.is_tensor(lora_b):
            continue
        if lora_b.shape[0] != perm.numel():
            raise ValueError(
                f'DeepSeek-V4.1 mega-attention wq_b LoRA rows {lora_b.shape[0]} do not match '
                f'the base weight permutation length {perm.numel()} ({module_name})')
        weights.lora_b = lora_b.index_select(0, perm.to(lora_b.device)).contiguous()
        permuted += 1
    if permuted:
        global _DSV41_WQB_PERM_LOGGED
        if not _DSV41_WQB_PERM_LOGGED:
            _DSV41_WQB_PERM_LOGGED = True
            from twinkle import get_logger
            get_logger().info('DeepSeek-V4.1 mega-attention: permuted wq_b LoRA B rows for %d modules', permuted)


_DSV41_WQB_PERM_LOGGED = False


class VLLMLoraWeights(Patch):

    def __call__(self, sampler, **kwargs):
        from twinkle.patch.vllm_moe_loader import patch_qwen35_moe_is_3d_moe_weight_false

        patch_qwen35_moe_is_3d_moe_weight_false()
        _enable_deepseek_v41_vl_lora()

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

            _align_dsv41_mega_wq_b_lora(lora, self._adapter_manager.model)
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

        if not hasattr(LRUCacheWorkerLoRAManager, '_old_load_adapter'):
            _old_load_adapter = LRUCacheWorkerLoRAManager._load_adapter
            LRUCacheWorkerLoRAManager._load_adapter = patched_load_adapter
            LRUCacheWorkerLoRAManager._old_load_adapter = _old_load_adapter
            if TokenizerGroup is not None:
                TokenizerGroup._old_get_lora_tokenizer = TokenizerGroup.get_lora_tokenizer
                TokenizerGroup.get_lora_tokenizer = patched_get_lora_tokenizer

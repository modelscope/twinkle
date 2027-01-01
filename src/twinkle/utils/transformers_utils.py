# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import re
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .logger import get_logger
from .utils import deep_getattr

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = get_logger()

_MISSING = object()

#: The spellings model authors use for the routed-expert count on an HF config.
EXPERT_COUNT_NAMES = ('num_experts', 'moe_num_experts', 'n_routed_experts', 'num_local_experts')


def routed_expert_count(config) -> Optional[int]:
    """The routed-expert count declared anywhere in a (possibly nested) HF config, else ``None``.

    The count lives under several spellings, and VL/omni models keep it on a nested text sub-config
    (``text_config`` / ``thinker_config.text_config``) rather than at the top level. A list value
    counts its first entry.
    """
    seen = set()

    def walk(cfg) -> Optional[int]:
        if id(cfg) in seen:
            return None
        seen.add(id(cfg))
        if isinstance(cfg, dict):
            items = list(cfg.items())
        elif hasattr(cfg, '__dict__'):
            items = list(vars(cfg).items())
        else:
            return None
        for key, value in items:
            if key in EXPERT_COUNT_NAMES:
                if isinstance(value, list):
                    value = value[0] if value else 0
                if isinstance(value, int) and value > 0:
                    return value
        for _, value in items:
            found = walk(value)
            if found:
                return found
        return None

    return walk(config)


#: The prefix a ``PeftModel`` puts in front of every wrapped-model parameter name.
_PEFT_NAME_PREFIX = 'base_model.model.'


def _revert_input(model, state_dict: 'Dict[str, torch.Tensor]') -> 'Dict[str, torch.Tensor]':
    """The dict transformers' revert matches on: a PEFT wrapper's ``.base_layer.`` segment is dropped."""
    from peft import PeftModel
    if isinstance(model, PeftModel):
        return {name.replace('.base_layer.', '.'): tensor for name, tensor in state_dict.items()}
    return state_dict


def _detach_peft_prefix(model, state_dict: 'Dict[str, torch.Tensor]') -> 'tuple':
    """Take PEFT's ``base_model.model.`` prefix off the names the reversion matches on.

    transformers' reverse renaming replaces the first ``model.`` occurrence in a name, and with the
    wrapper prefix attached that occurrence is the one inside ``base_model.``: the wrapper gets renamed
    instead of the weight (``base_model.model.lm_head.weight`` -> ``base_backbone.model.lm_head.weight``,
    which no engine can load). Returns ``(names, prefix)``; the prefix is ``''`` unless every name
    carries it, so a mixed dict keeps today's behaviour.
    """
    from peft import PeftModel
    if not isinstance(model, PeftModel) or not state_dict:
        return state_dict, ''
    if not all(name.startswith(_PEFT_NAME_PREFIX) for name in state_dict):
        return state_dict, ''
    return {name[len(_PEFT_NAME_PREFIX):]: tensor for name, tensor in state_dict.items()}, _PEFT_NAME_PREFIX


def _was_applied(conversion) -> bool:
    """Whether a load-time conversion matched at least one checkpoint weight."""
    was_used = getattr(conversion, 'was_used', None)
    return True if was_used is None else bool(was_used())


def _applied_conversions(model) -> list:
    """The model's load-time conversions that matched at least one checkpoint weight.

    ``from_pretrained`` attaches ``[c for c in weight_mapping if c.was_used()]`` while the DeepSpeed
    zero3 loader attaches the whole mapping; reversing one that never matched renames weights into a
    layout this checkpoint never used.
    """
    return [c for c in (getattr(model, '_weight_conversions', None) or []) if _was_applied(c)]


@contextmanager
def _applied_weight_conversions(model):
    """Expose only the conversions that matched at load, for the duration of one reversion."""
    conversions = getattr(model, '_weight_conversions', None)
    if not conversions:
        yield
        return
    applied = _applied_conversions(model)
    if len(applied) == len(conversions):
        yield
        return
    own = model.__dict__.get('_weight_conversions', _MISSING)
    model._weight_conversions = applied
    try:
        yield
    finally:
        if own is _MISSING:
            delattr(model, '_weight_conversions')
        else:
            model._weight_conversions = own


def convert_weight_keys(state_dict: 'Dict[str, torch.Tensor]', model) -> 'Dict[str, torch.Tensor]':
    """Map transformers 5 runtime parameter names back to checkpoint keys.

    transformers 5.x keeps some weights in memory under names and layouts that differ from
    the checkpoint (MoE experts are fused into ``experts.gate_up_proj``, some modules are
    renamed) and only undoes that in ``save_pretrained``. A sampler's ``load_weights`` reads
    checkpoint keys, so every sender of a full model has to apply the same reversion.
    Models without conversion rules get their input back unchanged.

    A PEFT wrapper inserts a ``.base_layer.`` segment into every LoRA-wrapped module (dropped so
    key-anchored rules still match) and prefixes every name with ``base_model.model.``; that prefix
    is taken off before the reversion and put back afterwards, because a prefix renaming rule would
    otherwise match the ``model.`` inside ``base_model.``. Callers strip the wrapper prefix
    afterwards with ``normalize_param_name``.
    """
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except ImportError:
        # transformers 4.x keeps runtime names equal to the checkpoint's: nothing to revert.
        revert_weight_conversion = None

    # A model without modules (a test double, a plain tensor bag) has no conversion rules to revert.
    if not hasattr(model, 'named_modules'):
        return state_dict
    state_dict = _revert_input(model, state_dict)
    state_dict, peft_prefix = _detach_peft_prefix(model, state_dict)
    if revert_weight_conversion is None:
        converted = dict(state_dict)
    else:
        with _applied_weight_conversions(model):
            converted = revert_weight_conversion(model, state_dict)
    if peft_prefix:
        converted = {peft_prefix + name: tensor for name, tensor in converted.items()}
    # Publication walks these keys one collective at a time; transformers' reversion does not
    # promise a rank-invariant order, so fix it here for every sender.
    return dict(sorted(converted.items()))


def revert_weight_chunks(model, state_dict: 'Dict[str, torch.Tensor]', max_bytes: int) -> 'List[Dict[str, Any]]':
    """Split ``state_dict`` into chunks ``convert_weight_keys`` can revert one at a time.

    transformers reverts a whole dict in one call, so reverting a publication in one go holds every
    converted tensor until the stream ends -- and the fused-expert re-split copies its input, so that
    is a model-sized buffer. Keys one reverse converter consumes together must stay in one chunk, so
    the grouping comes from the model's own reverse conversions; when they cannot be read the dict
    comes back as a single chunk, which is what an unchunked publication does today.
    """
    source = _revert_input(model, state_dict)
    group_of = _revert_group_ids(model, list(source))
    if group_of is None:
        return [source]
    groups: Dict[str, List[str]] = {}
    for name in sorted(source):
        groups.setdefault(group_of[name], []).append(name)
    chunks, chunk, size = [], {}, 0
    for names in groups.values():
        group_bytes = sum(_tensor_bytes(source[name]) for name in names)
        if chunk and size + group_bytes > max_bytes:
            chunks.append(chunk)
            chunk, size = {}, 0
        chunk.update({name: source[name] for name in names})
        size += group_bytes
    if chunk:
        chunks.append(chunk)
    return chunks


def _revert_group_ids(model, keys: List[str]) -> Optional[Dict[str, str]]:
    """``key`` -> the group ``revert_weight_conversion`` converts it with; None when it cannot be derived.

    Mirrors how that function builds its reverse conversions, so keys one converter consumes together
    (a fused tensor re-assembled from several runtime ones) land in one group.
    """
    try:
        from transformers.core_model_loading import WeightConverter, WeightRenaming, apply_converters, apply_renamings
    except ImportError:
        return None
    conversions = _applied_conversions(model)
    if not conversions:
        return None
    try:
        reversed_conversions = [conversion.reverse_transform() for conversion in conversions[::-1]]
    except Exception:
        # revert_weight_conversion builds the same list and fails there too; keep its failure.
        return None
    converters = [c for c in reversed_conversions if isinstance(c, WeightConverter)]
    renamings = [c for c in reversed_conversions if isinstance(c, WeightRenaming)]
    prefixed = bool(keys) and all(key.startswith(_PEFT_NAME_PREFIX) for key in keys)
    group_of = {}
    for key in keys:
        probe = key[len(_PEFT_NAME_PREFIX):] if prefixed else key
        renamed, pattern = apply_converters(probe, converters) if converters else (probe, None)
        group_of[key] = renamed if pattern is not None else apply_renamings(probe, renamings)
    return group_of


def _tensor_bytes(tensor) -> int:
    """Bytes a tensor occupies once gathered: ZeRO-3 keeps the real shape in ``ds_shape``."""
    size = tensor.element_size()
    for dim in _full_param_shape(tensor):
        size *= dim
    return size


def is_flash_linear_attention_available() -> bool:
    """transformers' flash-linear-attention gate; False on transformers 4.x, which predates it."""
    try:
        from transformers.utils.import_utils import is_flash_linear_attention_available as available
    except ImportError:
        return False
    return available()


def load_fla_kernels():
    """Load FLA's native convolution and delta rule across its module layouts."""
    try:
        from fla.modules.causal_conv1d import causal_conv1d
    except ModuleNotFoundError as exc:
        if exc.name != 'fla.modules.causal_conv1d':
            raise
        from fla.modules.convolution import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return causal_conv1d, chunk_gated_delta_rule


def is_flash_attention_implementation(attn_implementation: Any) -> bool:
    """Return whether an attention backend belongs to the FlashAttention family."""
    if not isinstance(attn_implementation, str):
        return False
    normalized = attn_implementation.strip().lower().replace('-', '_')
    return 'flash_attention' in normalized or 'flash_attn' in normalized


# GatedDeltaNet classes twinkle patches; matched on exact (module, class name) so user
# subclasses do not inherit support through the MRO.
GATED_DELTA_NET_CLASSES = (
    ('transformers.models.qwen3_5.modeling_qwen3_5', 'Qwen3_5GatedDeltaNet'),
    ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeGatedDeltaNet'),
    ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextGatedDeltaNet'),
    ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextGatedDeltaNet'),
)


def is_gated_delta_net(module: Any) -> bool:
    """Whether ``module`` is exactly one of :data:`GATED_DELTA_NET_CLASSES`."""
    cls = type(module)
    return (cls.__module__, cls.__name__) in GATED_DELTA_NET_CLASSES


def iter_gated_delta_net_classes():
    """Yield the :data:`GATED_DELTA_NET_CLASSES` importable with the installed transformers."""
    for module_name, class_name in GATED_DELTA_NET_CLASSES:
        try:
            yield getattr(importlib.import_module(module_name), class_name)
        except Exception:
            continue


def unwrap_tokenizer(processor: Any) -> Any:
    """The tokenizer behind ``processor``; ``processor`` itself when it already is a tokenizer.

    ``.tokenizer`` is unwrapped only when the processor is not a ``PreTrainedTokenizerBase``:
    ``MistralCommonBackend`` is one, yet its inner ``.tokenizer`` lacks the pad/eos ids.
    """
    from transformers import PreTrainedTokenizerBase

    if not isinstance(processor, PreTrainedTokenizerBase) and hasattr(processor, 'tokenizer'):
        return processor.tokenizer
    return processor


def align_logps_to_mask(
    ragged: Any,
    mask: 'torch.Tensor',
    dtype: 'torch.dtype',
    *,
    strict: bool = True,
    broadcast_scalar: bool = True,
) -> Optional['torch.Tensor']:
    """Scatter ragged per-sample values onto the trainable positions of ``mask``.

    Supported forms, disambiguated by length exactly like ``GRPOLoss._pad_and_align_to_batch``
    (the two must agree): response-only (``len == mask[i].sum()``), right-padded full-sequence
    (``len >= seq_len``; index by the mask, never ``vals[:n_pos]``), and unpadded full-sequence
    (``last masked position < len < seq_len``). Rows shorter than their farthest masked position
    raise with ``strict`` (default); only the sampler-reconciliation lane passes ``strict=False``
    and ``broadcast_scalar=False`` to report gaps instead of failing.
    """
    import torch

    device = mask.device
    batch_size, seq_len = mask.shape

    if isinstance(ragged, torch.Tensor):
        t = ragged.to(device=device, dtype=dtype)
        if t.shape == (batch_size, seq_len):
            return t
        if t.dim() == 2 and t.shape[0] != batch_size:
            # Extra rows would be silently dropped and missing rows would raise a bare
            # IndexError below -- both are caller contract errors.
            raise ValueError(f'2D alignment input has {t.shape[0]} rows but the mask batch is '
                             f'{batch_size}: {tuple(t.shape)} vs mask {tuple(mask.shape)}')
        # Fall through to the list path (row-wise scatter).
        ragged = [t[i] for i in range(min(batch_size, t.shape[0]))]

    if not isinstance(ragged, (list, tuple)):
        return None

    result = torch.zeros((batch_size, seq_len), dtype=dtype, device=device)
    for i, sample in enumerate(ragged):
        if i >= batch_size:
            break
        pos = mask[i].nonzero(as_tuple=True)[0]
        if len(pos) == 0:
            continue
        if isinstance(sample, (int, float)):
            result[i, pos] = float(sample)
            continue
        vals = torch.as_tensor(sample, dtype=dtype, device=device).flatten()
        n = int(vals.numel())
        n_pos = len(pos)
        last_pos = int(pos[-1].item())
        if n == 1 and broadcast_scalar:
            # Scalar form broadcast to every masked position (loss side: n_sample == 1).
            result[i, pos] = vals[0]
        elif n == n_pos:
            # Response-only form (e.g. old_logps from vLLM).
            result[i, pos] = vals
        elif n >= seq_len:
            # Padded full-sequence form: select the masked positions.
            result[i, pos] = vals[:seq_len][mask[i]]
        elif n > 0 and last_pos < n:
            # Unpadded full-sequence form (same contract as GRPOLoss._pad_and_align_to_batch):
            # select the masked positions.
            result[i, pos] = vals[pos]
        else:
            # Shorter than the farthest masked position: unusable for every consumer.
            if strict:
                # Fail loud exactly like GRPOLoss._raise_alignment_mismatch -- silent zeros
                # would compute ratios on tokens the loss never optimises.
                raise AssertionError(f'data/mask length mismatch at sample {i}: '
                                     f'n_pos={n_pos}, n_sample={n}, seq_len={seq_len} '
                                     '(expected n_sample == n_pos for response-only form, or all masked positions '
                                     'to exist in the per-sample full-sequence form)')
            # Reconciliation lane: leave zeros so the coverage mask reports the gap.
    return result


def filter_from_config_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    load_only_keys = {
        'cache_dir',
        'device_map',
        'force_download',
        'ignore_mismatched_sizes',
        'local_files_only',
        'low_cpu_mem_usage',
        'max_memory',
        'offload_buffers',
        'offload_folder',
        'offload_state_dict',
        'output_loading_info',
        'proxies',
        'resume_download',
        'revision',
        'state_dict',
        'subfolder',
        'token',
        'tokenizer_id',
        'trust_remote_code',
        'use_safetensors',
        'weights_only',
    }
    return {key: value for key, value in kwargs.items() if key not in load_only_keys}


def find_layers(
    model: 'nn.Module',
    cond: Callable[[str, 'nn.Module'], bool],
    sub_module: Optional[str] = None,
    min_name_len: Optional[int] = None,
) -> List[str]:
    # The content of target_module_names cannot exist in inner_nodes.
    sub_module_str = sub_module
    if sub_module is None:
        sub_module = model
    else:
        sub_module = deep_getattr(model, sub_module)
    inner_nodes = set()
    for name, module in model.named_modules():
        name = re.sub(r'\d+\.', '{}.', name)
        if not cond(name, module):
            inner_nodes.add(name)
    target_module_names = set()
    for name, module in sub_module.named_modules():
        if sub_module_str:
            name = f'{sub_module_str}.{name}' if name else sub_module_str
        if cond(name, module):
            module_name_list = name.split('.')
            module_name = module_name_list.pop()
            i = 1
            for inner_node in inner_nodes:
                while module_name_list and inner_node.endswith(re.sub(
                        r'\d+\.', '{}.', module_name)) or min_name_len and i < min_name_len:
                    module_name = f'{module_name_list.pop()}.{module_name}'
                    i += 1
            target_module_names.add(module_name)
    return list(target_module_names)


def find_all_linears(model, model_arch=None, extra_layers=None, sub_module=None):
    if model_arch is None:
        model_arch = model.model_meta.model_arch
    # lm_head
    if model_arch and model_arch.lm_head:
        output = model_arch.lm_head
        idx = output.rfind('.')
        lm_head_name = output[idx + 1:]
    else:
        lm_head_name = 'lm_head'
    # 'score', 'classifier': classification model
    # 'v_head': reward model
    ignore_layers = [lm_head_name, 'score', 'v_head', 'classifier'] + ['lora_A', 'lora_B', 'base_layer']
    ignore_linear_cls = [
        'glulinear'  # phi4-mm
    ]

    def _cond(name, module):
        module_name = module.__class__.__name__.lower()
        if (extra_layers and isinstance(module, tuple(extra_layers)) or
            ('linear' in module_name and all(linear_cls not in module_name
                                             for linear_cls in ignore_linear_cls))) and all(layer not in name
                                                                                            for layer in ignore_layers):
            return True
        return False

    return find_layers(model, _cond, sub_module=sub_module)


def get_modules_to_not_convert(model):
    if not hasattr(model, 'model_meta') or not hasattr(model, 'model_info'):
        return
    model_arch = model.model_meta.model_arch
    prefix_list = []
    suffix_list = []
    if model.model_info.is_moe_model:
        suffix_list += ['mlp.gate', 'mlp.shared_expert_gate']
    if model_arch is not None:
        for key in ['vision_tower', 'aligner']:
            value = getattr(model_arch, key, None)
            if value:
                prefix_list += value
    suffix_list.append('lm_head')
    res = []
    for n, m in model.named_modules():
        if 'linear' in m.__class__.__name__.lower() and (any(n.endswith(suffix) for suffix in suffix_list)
                                                         or any(n.startswith(prefix) for prefix in prefix_list)):
            res.append(n)
    return res if res else None


def get_llm_model(model, *, model_meta=None, inner_backbone: bool = True):
    """Best-effort extraction of the LLM module from a (possibly wrapped) model.

    Unwraps parallel (DDP/FSDP/Accelerate) and PEFT/Swift wrappers, locates the LLM via
    ``model_meta.model_arch.language_model``, and optionally returns the inner backbone
    (e.g. ``QwenModel``/``LlamaModel``) via ``.model``.
    """
    # 1) Unwrap parallel wrappers (Accelerate).
    try:
        from accelerate.utils import extract_model_from_parallel  # type: ignore

        model = extract_model_from_parallel(model)
    except Exception:
        pass

    # 2) Unwrap PEFT wrappers.
    try:
        from peft import PeftModel  # type: ignore

        if isinstance(model, PeftModel):
            model = model.model
    except Exception:
        pass

    # 3) Locate the language model module in multimodal containers via model_meta.
    if model_meta is None:
        model_meta = getattr(model, 'model_meta', None)
    llm_model = model
    model_arch = getattr(model_meta, 'model_arch', None) if model_meta is not None else None
    llm_prefix = getattr(model_arch, 'language_model', None) if model_arch is not None else None
    if llm_prefix:
        # Convention: `language_model` is a list of candidate prefixes.
        llm_model = deep_getattr(model, llm_prefix[0])
    else:
        llm_model = getattr(model, 'language_model', model)

    # 4) Return the inner backbone if requested.
    if inner_backbone:
        if hasattr(llm_model, 'thinker'):
            llm_model = llm_model.thinker.model
        elif hasattr(llm_model, 'model'):
            llm_model = llm_model.model
    return llm_model


def _full_param_shape(param) -> tuple:
    """The unpartitioned shape of a parameter.

    DeepSpeed ZeRO-3 leaves an empty 1-D placeholder in a partitioned parameter and keeps the real
    shape in ``ds_shape``, so ``param.shape`` there reports the placeholder, not the tensor.
    """
    ds_shape = getattr(param, 'ds_shape', None)
    if ds_shape is not None:
        return tuple(ds_shape)
    return tuple(param.shape)


def _is_zero3_partitioned(param) -> bool:
    """True for a parameter ``deepspeed.zero.Init`` partitioned at load time (ZeRO-3 / ZeRO-3 offload)."""
    return hasattr(param, 'ds_id') and hasattr(param, 'ds_shape')


def ensure_input_embedding_vocab(model, tokenizer) -> None:
    """Widen a checkpoint's embedding to the tokenizer vocab, input plus vocab head.

    Shared by the training model and the sampler engine: both must cover the tokenizer,
    or special tokens the template emits index past the embedding rows.
    """
    emb = model.get_input_embeddings()
    if emb is None:
        return
    if getattr(emb, 'weight', None) is None:
        # Custom embeddings (e.g. Molmo2Embedding stores ``embedding``/``new_embedding``, not ``weight``) need
        # model-specific widening; leave the checkpoint embedding untouched rather than crash the build.
        logger.warning(f'{type(emb).__name__} exposes no .weight; cannot widen it to the tokenizer vocab '
                       f'{len(tokenizer)}. A token id past the embedding rows fails at the first forward.')
        return
    new_vocab = len(tokenizer)
    emb_shape = _full_param_shape(emb.weight)
    if len(emb_shape) == 2 and new_vocab <= emb_shape[0]:
        return
    if _is_zero3_partitioned(emb.weight):
        # Widening replaces the parameter, and a partitioned parameter cannot be replaced from here:
        # the replacement would have to be partitioned again, which needs the DeepSpeed config.
        raise RuntimeError(
            f'cannot widen the input embedding from {emb_shape[0] if emb_shape else None} to the tokenizer vocab '
            f'{new_vocab}: the embedding weight is a DeepSpeed ZeRO-3 partitioned parameter (placeholder shape '
            f'{tuple(emb.weight.shape)}, real shape {emb_shape}). Widen the checkpoint embedding before ZeRO-3 '
            'partitions it, or run without ZeRO-3 (zero3 / zero3_offload).')
    if len(emb_shape) != 2:
        raise RuntimeError(f'cannot widen the input embedding to the tokenizer vocab {new_vocab}: '
                           f'{type(emb).__name__}.weight has shape {tuple(emb.weight.shape)}, '
                           'which is not a 2-D vocabulary matrix.')
    old_vocab = emb_shape[0]
    import torch
    from torch import nn
    head = model.get_output_embeddings()
    head_weight = getattr(head, 'weight', None)
    # A vocab head has one row per id; a score head (reward v_head / seq_cls) has num_labels.
    head_is_vocab = head_weight is not None and head_weight.shape[0] == old_vocab
    head_tied = head_is_vocab and head_weight is emb.weight
    new_emb = nn.Embedding(new_vocab, emb.weight.shape[1], dtype=emb.weight.dtype, device=emb.weight.device)
    if emb.weight.device.type != 'meta':
        with torch.no_grad():
            new_emb.weight[:old_vocab] = emb.weight
            # New rows take the mean of the existing embeddings (matching resize_token_embeddings);
            # a fresh N(0,1) row on tokens present in every input overflows the forward to NaN.
            new_emb.weight[old_vocab:] = emb.weight.mean(dim=0, keepdim=True)
    try:
        model.set_input_embeddings(new_emb)
    except NotImplementedError:
        # Some remote-code models (e.g. Qwen3-TTS) expose get_input_embeddings but decline set_input_embeddings;
        # leave the embedding untouched, since widening only the head would desynchronize them.
        logger.warning(f'{type(model).__name__} does not implement set_input_embeddings; cannot widen the '
                       f'embedding from {old_vocab} to the tokenizer vocab {new_vocab}. Special tokens the '
                       'template emits past the embedding rows fail at the first forward.')
        return
    if head_tied:
        model.tie_weights()
        # tie_weights follows config.tie_word_embeddings; a head that shares the embedding through
        # the checkpoint's own code is rebound here so it follows the widened embedding either way.
        if getattr(head, 'weight', None) is not new_emb.weight:
            head.weight = new_emb.weight
    elif head_is_vocab:
        # A narrow head cannot represent the template's special tokens (internlm2's tokenizer adds ids past
        # vocab_size), which the fused triton CE turns into a silent NaN loss. Only the parameters are widened.
        new_weight = nn.Parameter(
            torch.empty(new_vocab, head_weight.shape[1], dtype=head_weight.dtype, device=head_weight.device),
            requires_grad=head_weight.requires_grad)
        if head_weight.device.type != 'meta':
            with torch.no_grad():
                new_weight[:old_vocab] = head_weight
                new_weight[old_vocab:] = head_weight.mean(dim=0, keepdim=True)
        head.weight = new_weight
    if head_is_vocab and getattr(head, 'bias', None) is not None and head.bias.shape[0] == old_vocab:
        # A vocab head's bias has one row per id, like its weight.
        new_bias = nn.Parameter(
            torch.zeros(new_vocab, dtype=head.bias.dtype, device=head.bias.device),
            requires_grad=head.bias.requires_grad)
        if head.bias.device.type != 'meta':
            with torch.no_grad():
                new_bias[:old_vocab] = head.bias
        head.bias = new_bias
    if head_is_vocab:
        # Remote code reshapes logits by model.vocab_size and reload sizes the head from config.vocab_size, so
        # both must follow the widened head or the checkpoint round-trips into a shape mismatch.
        model.vocab_size = new_vocab
        config = getattr(model, 'config', None)
        if config is not None:
            config.vocab_size = new_vocab
    logger.info_once(
        '[TransformersModel] widened input embedding %d -> %d to cover the tokenizer vocab '
        '(output head: %s).', old_vocab, new_vocab, 'tied' if head_tied else
        ('widened' if head_is_vocab else 'score head, keeps its width'))

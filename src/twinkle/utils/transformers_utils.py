# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .utils import deep_getattr

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


def is_flash_attention_implementation(attn_implementation: Any) -> bool:
    """Return whether an attention backend belongs to the FlashAttention family."""
    if not isinstance(attn_implementation, str):
        return False
    normalized = attn_implementation.strip().lower().replace('-', '_')
    return 'flash_attention' in normalized or 'flash_attn' in normalized


def unwrap_tokenizer(processor: Any) -> Any:
    """The tokenizer behind ``processor``; ``processor`` itself when it already is a tokenizer.

    ``.tokenizer`` is unwrapped only when the processor is not a ``PreTrainedTokenizerBase``.
    ``MistralCommonBackend`` (tekken) IS a ``PreTrainedTokenizerBase`` -- it carries the pad / eos
    ids -- yet also exposes a ``.tokenizer`` holding the raw ``mistral_common`` object, which has
    neither; an unconditional unwrap grabs that inner object. Every "tokenizer of whatever processor
    was loaded" lookup goes through here, so the rule has one owner.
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

    Two per-sample forms are supported, disambiguated by length exactly like
    ``GRPOLoss._pad_and_align_to_batch`` (the two MUST agree, otherwise the metric
    reports ratios computed on different tokens than the loss optimises):
      * Response-only form (``len == mask[i].sum()``): scattered directly.
      * Full-sequence form (``len >= mask.shape[1]``, right-padded): sliced to
        ``seq_len`` and indexed by ``mask[i]`` first.  This is what a ref/old model
        forward returns; its padding width is the max over the WHOLE micro batch
        before the dp split, so it is routinely LONGER than the local ``logps``
        (which is padded only to the local rank's max).  Taking ``vals[:n_pos]``
        instead would read prompt positions and silently misalign every ratio.
      * Unpadded full-sequence form (``last masked position < len < seq_len``): the
        masked positions are gathered directly -- the same contract the loss side
        (``GRPOLoss._pad_and_align_to_batch``) enforces for per-sample RL fields
        that arrive un-padded while the batch is right-padded.
    Anything shorter than its farthest masked position is unusable: with ``strict``
    (the default, every ratio/advantage consumer) it is rejected exactly like
    ``GRPOLoss._pad_and_align_to_batch`` -- a silent zero would report ratios on tokens
    the loss never optimises. Only the sampler-reconciliation lane passes
    ``strict=False``: its whole job is to REPORT such gaps (sampler_token_delta), so a
    short row contributes zero coverage there instead of killing the panel. That lane
    also passes ``broadcast_scalar=False``: its rows are per-token logps, so a 1-element
    row is a one-token response (possibly short), never a scalar to broadcast.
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
            raise ValueError(
                f'2D alignment input has {t.shape[0]} rows but the mask batch is '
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
            # Unpadded full-sequence form -- the same contract the loss side enforces
            # (GRPOLoss._pad_and_align_to_batch): per-sample RL fields may arrive
            # un-padded while the batch is right-padded; select the masked positions.
            result[i, pos] = vals[pos]
        else:
            # Shorter than the farthest masked position: unusable for every consumer.
            if strict:
                # Fail loud exactly like GRPOLoss._raise_alignment_mismatch -- silent zeros
                # would compute ratios on tokens the loss never optimises.
                raise AssertionError(
                    f'data/mask length mismatch at sample {i}: '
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

    This mirrors the common pattern used by Swift/PEFT/Accelerate stacks:
    - unwrap parallel wrappers (DDP/FSDP/Accelerate)
    - unwrap PEFT/Swift wrappers (if present)
    - use `model_meta.model_arch.language_model` to locate the LLM in multimodal models
    - optionally return the inner backbone (e.g. `QwenModel`/`LlamaModel`) via `.model`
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


def strip_vision_modules(model: 'nn.Module', model_arch: dict[str, list[Any]]) -> list[tuple[str, int]]:
    """Remove the vision tower / aligner submodules for the ``language_model_only`` opt-in.

    Text-only training never runs the tower, so its weights are dead ballast (resident sharded
    copies plus checkpoint IO). Modules are removed AFTER ``from_pretrained`` (the load peak still
    includes the tower) and BEFORE LoRA / strategy wrapping, so target expansion, freeze logic and
    the vision keepalive hooks see a plain text model. Declared-but-missing prefixes (a text-only
    checkpoint carrying a multimodal ``model_arch``) are tolerated; the roles are cleared either way.

    Args:
        model: The loaded (possibly meta-device) HF model.
        model_arch: The normalized role mapping with 'vision_tower' / 'aligner' prefix lists; both
            roles are cleared in place.

    Returns:
        List of ``(prefix, removed_param_count)`` for every module actually deleted.
    """
    import torch

    removed: list[tuple[str, int]] = []
    for role in ('vision_tower', 'aligner'):
        for prefix in list(model_arch.get(role) or []):
            parent = model
            for part in prefix.split('.')[:-1]:
                parent = getattr(parent, part, None)
                if parent is None:
                    break
            name = prefix.rsplit('.', 1)[-1]
            module = getattr(parent, name, None) if parent is not None else None
            if not isinstance(module, torch.nn.Module):
                continue
            param_count = sum(parameter.numel() for parameter in module.parameters())
            delattr(parent, name)
            removed.append((prefix, param_count))
        model_arch[role] = []
    return removed

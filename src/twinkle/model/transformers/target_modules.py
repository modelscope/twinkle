# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-agnostic LoRA ``target_modules`` resolution for the transformers backend.

``all-linear`` resolves differently by model kind. On a multimodal model it narrows to a regex
anchored at the *unfrozen* towers' prefixes (the ``freeze_llm`` / ``freeze_vit`` / ``freeze_aligner``
partition arrives as the ``model_arch`` mapping); on a dense model PEFT's own expansion is kept
unless it cannot adapt every linear. Megatron resolves its mcore module names on its own.

Runs worker-side: under Ray the driver only holds a proxy model.
"""
from __future__ import annotations

import re
from torch import nn
from typing import Any, Callable, Dict, List, Optional

from twinkle.utils import deep_getattr, get_logger

logger = get_logger()

__all__ = [
    'get_multimodal_target_regex', 'find_all_linears', 'find_layers', 'find_norm', 'find_embedding',
    'narrow_multimodal_all_linear', 'expand_dense_all_linear', 'expand_modules_to_save'
]

#: Linear-like classes that are not ``nn.Linear`` / ``Conv1D``: LoRA targets all the same, so neither
#: the all-linear search nor PEFT's own all-linear expansion may treat them as "invisible" linears.
GLU_LINEAR_CLS = ('glulinear', 'gemma4clippablelinear')  # phi4-mm, gemma4

#: ``nn.Linear`` subclasses whose forward is not a plain matmul (e.g. block-diagonal
#: DeepseekV4GroupedLinear): the standard LoRA residual shape-mismatches, so exclude them.
NON_PLAIN_LINEAR_CLS = ('deepseekv4groupedlinear', )


def find_layers(model: nn.Module,
                cond: Callable[[str, nn.Module], bool],
                sub_module: str | None = None,
                min_name_len: int | None = None) -> list[str]:
    """The *leaf* module names under ``sub_module`` satisfying ``cond``, disambiguated against inner nodes.

    PEFT matches a list target by ``key.endswith('.' + name)``, so a leaf is lengthened with just
    enough parents to stay unique. Names stay relative to ``sub_module`` (the caller anchors them
    at the tower prefix).
    """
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
                # module_name_list must gate BOTH branches: popping an already-empty list on a
                # top-level single-segment leaf would raise IndexError.
                while module_name_list and (inner_node.endswith(re.sub(r'\d+\.', '{}.', module_name)) or
                                            (min_name_len and i < min_name_len)):
                    module_name = f'{module_name_list.pop()}.{module_name}'
                    i += 1
            target_module_names.add(module_name)
    return list(target_module_names)


def find_all_linears(model: nn.Module,
                     lm_head: str | None = None,
                     extra_layers: list[type] | None = None,
                     sub_module: str | None = None,
                     include_adapted: bool = False) -> list[str]:
    """Every LoRA-able linear leaf under ``model`` (or ``sub_module``), by class-name heuristic.

    Matching ``'linear' in class_name`` also catches parallel / fused linears defined in remote
    code. Output / classification / reward heads are excluded by name (``lm_head`` is the loader's
    declared head name). ``include_adapted`` also counts a LoRA wrapper around a plain linear as a
    leaf, so narrowing a tenant's targets on an already-patched multi-tenant model still sees them.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer
    if lm_head:
        lm_head_name = lm_head[lm_head.rfind('.') + 1:]
    else:
        lm_head_name = 'lm_head'
    # 'score' / 'classifier': sequence-classification head; 'v_head': reward-model head. The lora_* /
    # base_layer entries keep an already-adapted model from being targeted through its own wrappers.
    ignore_layers = [lm_head_name, 'score', 'v_head', 'classifier', 'lora_A', 'lora_B', 'base_layer']
    ignore_linear_cls = list(GLU_LINEAR_CLS) + list(NON_PLAIN_LINEAR_CLS)

    def _cond(name: str, module: nn.Module) -> bool:
        module_name = module.__class__.__name__.lower()
        # Non-plain nn.Linear subclasses (block-diagonal grouped forward) can never carry the
        # standard LoRA residual -- exclude them even when extra_layers isinstance-matches them.
        if any(linear_cls in module_name for linear_cls in NON_PLAIN_LINEAR_CLS):
            return False
        # Class-name matching also catches containers such as *LinearAttention; only leaves can
        # carry a LoRA residual directly.
        class_match = ('linear' in module_name
                       and all(linear_cls not in module_name for linear_cls in ignore_linear_cls)
                       and next(module.children(), None) is None)
        # A LoRA wrapper has children (base_layer / lora_A / ...), so the leaf test above skips it;
        # for tenant narrowing on a patched model the wrapper itself is the linear to target.
        adapted_linear = (
            include_adapted and isinstance(module, BaseTunerLayer)
            and isinstance(getattr(module, 'base_layer', None), nn.Linear))
        if (extra_layers and isinstance(module, tuple(extra_layers)) or class_match or adapted_linear) and all(
                layer not in name for layer in ignore_layers):
            return True
        return False

    return find_layers(model, _cond, sub_module=sub_module)


def find_norm(model: nn.Module) -> list[str]:
    """Every normalization leaf under ``model``, by class identity / name heuristic.

    Expands the ``'all-norm'`` shorthand in ``modules_to_save``; matching ``nn.LayerNorm`` plus a
    ``'rmsnorm'`` class-name check also catches fused RMSNorm defined in remote code.
    """
    return find_layers(
        model, lambda name, module: isinstance(module, nn.LayerNorm) or 'rmsnorm' in module.__class__.__name__.lower())


def find_embedding(model: nn.Module) -> list[str]:
    """Every ``nn.Embedding`` leaf under ``model``, to expand the ``'all-embedding'`` shorthand in
    ``modules_to_save``."""
    return find_layers(model, lambda name, module: isinstance(module, nn.Embedding))


def get_multimodal_target_regex(model: nn.Module,
                                model_arch: dict[str, Any],
                                *,
                                freeze_llm: bool = False,
                                freeze_vit: bool = True,
                                freeze_aligner: bool = True,
                                include_embedding: bool = False) -> str:
    """A PEFT target regex covering exactly the linear layers of the *unfrozen* towers.

    Each unfrozen tower contributes an alternative anchored at its name prefix; when the vision
    tower is targeted, aligner prefixes are added as a negative lookahead (the aligner nests under
    it, and its own alternative claims it when unfrozen).

    Raises when every tower is frozen or the declared towers resolve to no linear at all.
    """
    modules: list[str] = []
    if not freeze_llm:
        modules += list(model_arch.get('language_model') or [])
    if not freeze_vit:
        modules += list(model_arch.get('vision_tower') or [])
    if not freeze_aligner:
        modules += list(model_arch.get('aligner') or [])
    if not modules:
        raise ValueError('freeze_llm / freeze_vit / freeze_aligner are all True, so a multimodal '
                         "'all-linear' LoRA has no tower left to adapt. Unfreeze at least one of them.")

    aligner = list(model_arch.get('aligner') or [])
    lm_head = model_arch.get('lm_head')
    extra_layers: list[type] = [nn.Embedding] if include_embedding else []

    res = []
    for module in modules:
        rejected_modules = []
        if not freeze_vit or not freeze_llm:
            for aligner_prefix in aligner:
                if aligner_prefix.startswith(f'{module}.'):
                    rejected_modules.append(aligner_prefix)

        sub_module = deep_getattr(model, module)
        if sub_module is None:
            logger.warning(f'multimodal target expansion: module {module!r} resolved to None; skipped.')
            continue
        if not isinstance(sub_module, nn.Module):
            logger.warning(f'multimodal target expansion: module {module!r} is not an nn.Module; skipped.')
            continue
        if isinstance(sub_module, nn.Linear) and module.endswith('lm_head'):
            # A tower entry that IS the output head (some loaders list lm_head under language_model):
            # never adapt the read-out head.
            target_modules: list[str] = []
        else:
            target_modules = find_all_linears(sub_module, lm_head, extra_layers, include_adapted=True)
        rejected_pattern = rf'(?!({"|".join(rejected_modules)}))' if rejected_modules else ''
        module_pattern = rf'{rejected_pattern}{re.escape(module)}'
        # An empty relative name denotes the module itself, e.g. a Linear aligner.
        if '' in target_modules:
            res.append(module_pattern)
        target_modules = [tm for tm in target_modules if tm]
        if target_modules:
            target_pattern = rf'.*\.({"|".join(target_modules)})'
            res.append(rf'{module_pattern}(?=\.){target_pattern}')

    if not res:
        raise ValueError(f'multimodal target expansion found no linear layer under the unfrozen towers {modules}; '
                         f'the threaded model_arch does not match this model. Check the loader\'s ModelArch.')
    # The QSA indexer (qwen4_exp/qwen4_moe) is not trained by the causal-LM loss; its linears share
    # leaf names with attention projections, so exclude the subtree by name, detected by class.
    # Inkling's loop-specific projections and MoE router are likewise excluded (main's
    # lora_exclude_modules), detected by the model's class names.
    class_names = [type(module).__name__.lower() for _, module in model.named_modules()]
    exclusions = []
    if any('qsaindexer' in name for name in class_names):
        exclusions.append(r'.*\bindexer\.')
    if any('inkling2loop' in name for name in class_names):
        exclusions.append(r'.*(?:sink_proj|sconv|message_gate|\.mlp\.gate)')
    prefix = rf'^(?!(?:{"|".join(exclusions)}))' if exclusions else '^'
    return rf'{prefix}({"|".join(res)})$'


def _unwrap_peft(model: nn.Module) -> nn.Module:
    """The base model under any ``PeftModel`` wrappers."""
    from peft import PeftModel
    while isinstance(model, PeftModel):
        model = model.get_base_model()
    return model


def _requests_all_linear(config) -> bool:
    """Whether ``target_modules`` still carries PEFT's ``all-linear`` sentinel, unresolved."""
    target = getattr(config, 'target_modules', None)
    return target == 'all-linear' or (isinstance(target, (list, tuple, set)) and 'all-linear' in target)


def narrow_multimodal_all_linear(model: nn.Module, config, model_arch: dict[str, Any], *, freeze_llm: bool,
                                 freeze_vit: bool, freeze_aligner: bool) -> None:
    """Narrow a multimodal model's ``all-linear`` to the linear layers of its *unfrozen* towers.

    PEFT's own expansion knows nothing about towers and would adapt the frozen ones as well. An
    explicit ``target_modules`` is the caller's choice and is left verbatim.

    Must run before ``strategy.prepare_adapter_config``: on peft < 0.22 that hook replaces the
    sentinel with an explicit name list, which is no longer recognized as ``all-linear`` here.
    """
    if not _requests_all_linear(config):
        return
    target = config.target_modules
    include_embedding = isinstance(target, (list, tuple, set)) and 'all-embedding' in target
    config.target_modules = get_multimodal_target_regex(
        _unwrap_peft(model),
        model_arch,
        freeze_llm=freeze_llm,
        freeze_vit=freeze_vit,
        freeze_aligner=freeze_aligner,
        include_embedding=include_embedding)


def expand_dense_all_linear(model: nn.Module, config, model_arch: dict[str, Any]) -> None:
    """Spell out the LoRA-able layers when PEFT's native ``all-linear`` cannot adapt every linear.

    PEFT's native expansion is kept as long as it works: the sentinel becomes an explicit list only
    for a quantized linear PEFT does not see, or a non-plain ``nn.Linear`` subclass whose forward
    cannot carry the standard LoRA residual. An explicit ``target_modules`` is left verbatim.
    """
    if not _requests_all_linear(config):
        return
    target = config.target_modules
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers.pytorch_utils import Conv1D

    base_model = _unwrap_peft(model)
    # A stacked 3D weight (fused MoE experts) is not an nn.Linear, so all-linear silently adapts none
    # of it; target_parameters is the only way in. Say so instead of training zero expert adapters.
    declared = set(getattr(config, 'target_parameters', None) or ())
    stacked = []
    for module_name, module in base_model.named_modules():
        if 'conv' in type(module).__name__.lower():
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param.ndim != 3:
                continue
            full = f'{module_name}.{param_name}' if module_name else param_name
            if any(full == t or full.endswith('.' + t) for t in declared):
                continue
            stacked.append(full)
    if stacked:
        logger.warning(f'all-linear does not adapt {len(stacked)} stacked (3D) weight parameters, '
                       f'e.g. {stacked[:3]}: they are not nn.Linear. Pass target_parameters to adapt '
                       'them, otherwise fused MoE experts train no adapter at all.')
    # Preserve PEFT's native expansion unless quantized linears are invisible to it.
    invisible = any(
        'linear' in type(module).__name__.lower() and not isinstance(module, (nn.Linear, Conv1D, BaseTunerLayer))
        and type(module).__name__.lower() not in GLU_LINEAR_CLS and not any(
            part in name for part in ('lora_A', 'lora_B', 'base_layer')) for name, module in base_model.named_modules())
    # Non-plain nn.Linear subclasses are visible to PEFT's native all-linear but cannot carry
    # the standard LoRA residual; switch to the explicit expansion, which skips them.
    non_plain = [
        name for name, module in base_model.named_modules() if type(module).__name__.lower() in NON_PLAIN_LINEAR_CLS
    ]
    if non_plain:
        logger.warning(f'all-linear: skipping non-plain grouped linear modules {non_plain} '
                       '(block-diagonal forward; standard LoRA residual does not shape-match).')
    if invisible or non_plain:
        expanded = find_all_linears(base_model, model_arch.get('lm_head'), extra_layers=[nn.Linear, Conv1D])
        if not expanded:
            raise ValueError("Dense 'all-linear' expansion found no LoRA-able layer; "
                             'pass target_modules explicitly.')
        config.target_modules = (
            expanded if isinstance(target, str) else list(
                dict.fromkeys([name for name in target if name != 'all-linear'] + expanded)))


def expand_modules_to_save(model: nn.Module, config) -> None:
    """Expand transformers/PEFT ``all-norm`` / ``all-embedding``; not used by Megatron."""
    modules_to_save = getattr(config, 'modules_to_save', None)
    if not modules_to_save:
        return
    shorthands = ('all-norm', 'all-embedding')
    if not any(name in shorthands for name in modules_to_save):
        return
    base_model = _unwrap_peft(model)
    expanded = [name for name in modules_to_save if name not in shorthands]
    for shorthand, finder in (('all-embedding', find_embedding), ('all-norm', find_norm)):
        if shorthand not in modules_to_save:
            continue
        found = finder(base_model)
        if not found:
            logger.warning(f'modules_to_save {shorthand!r} matched no module on this model; ignored.')
        expanded += found
    config.modules_to_save = list(dict.fromkeys(expanded))

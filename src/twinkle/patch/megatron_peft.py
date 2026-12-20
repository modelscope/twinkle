import dataclasses
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, List

from twinkle.patch import Patch

if TYPE_CHECKING:
    import torch.nn as nn


@contextmanager
def peft_config_snapshot(root: Any) -> Iterator[None]:
    """Let peft's config snapshot read per-layer attributes off a heterogeneous transformers config.

    peft's ``get_model_config`` falls back to ``dataclasses.asdict`` for a config without
    ``to_dict``; Megatron's dataclass config carries the HF config as a field. transformers 5
    raises ``AmbiguousGlobalPerLayerAttributeError`` when a per-layer attribute is read off the
    global config. The snapshot only copies values, which are per-layer correct, so the flag is
    turned on for every ``PretrainedConfig`` reachable from ``root`` and restored afterwards.
    """
    from transformers import PretrainedConfig

    touched = []
    seen = set()

    def _walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, PretrainedConfig):
            touched.append((obj, obj.allow_global_per_layer_attribute_access))
            obj.allow_global_per_layer_attribute_access = True
        if isinstance(obj, (list, tuple)):
            children = obj
        elif isinstance(obj, dict):
            children = obj.values()
        elif isinstance(obj, PretrainedConfig) or dataclasses.is_dataclass(obj):
            # asdict reads dataclass fields, which all live in the instance dict.
            children = vars(obj).values()
        else:
            return
        for child in children:
            _walk(child)

    _walk(root)
    try:
        yield
    finally:
        for config, previous in reversed(touched):
            config.allow_global_per_layer_attribute_access = previous


class MegatronPeft(Patch):
    _peft_patched = False

    def __call__(self, *args, **kwargs):
        from peft.tuners.tuners_utils import BaseTuner

        if MegatronPeft._peft_patched:
            return

        def _check_merge_allowed(*args, **kwargs):
            pass

        BaseTuner._check_merge_allowed = _check_merge_allowed

        _origin_get_tied_target_modules = BaseTuner._get_tied_target_modules

        def _get_tied_target_modules(self, model: 'nn.Module') -> List[str]:
            try:
                return _origin_get_tied_target_modules(self, model)
            except AttributeError:
                # Megatron's TransformerConfig doesn't have .get() method
                # Check share_embeddings_and_output_weights instead
                tied_target_modules = []
                if getattr(model, 'share_embeddings_and_output_weights', False):
                    for target_module in self.targeted_module_names:
                        module_name = target_module.split('.')[-1]
                        if module_name in ['output_layer', 'embedding', 'word_embeddings']:
                            tied_target_modules.append(target_module)
                return tied_target_modules

        BaseTuner._get_tied_target_modules = _get_tied_target_modules
        MegatronPeft._peft_patched = True

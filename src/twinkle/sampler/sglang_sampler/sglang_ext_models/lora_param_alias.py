# Copyright (c) ModelScope Contributors. All rights reserved.
"""Keep a LoRA-wrapped layer's pre-wrap parameter paths resolvable for base weight updates.

sglang's ``BaseLayerWithLoRA`` re-exposes only ``weight`` / ``bias`` on the wrapper, so a wrapped
``FusedMoE`` keeps ``w13_weight`` / ``w2_weight`` reachable only under ``base_layer``. A base weight
update maps to the pre-wrap name (``...experts.w13_weight``) and ``load_weights`` then raises
``KeyError``. Aliasing the base layer's direct parameters on the wrapper keeps both paths pointing at
the same tensor, so the update writes the real parameter.
"""
from sglang.srt.lora.layers import BaseLayerWithLoRA

_base_init = BaseLayerWithLoRA.__init__


def _init_with_param_aliases(self, base_layer, *args, **kwargs):
    _base_init(self, base_layer, *args, **kwargs)
    for name, param in base_layer.named_parameters(recurse=False):
        if name in self._parameters or name in self._buffers or hasattr(self, name):
            continue
        self.register_parameter(name, param)


if not getattr(BaseLayerWithLoRA, '_twinkle_param_aliases', False):
    BaseLayerWithLoRA.__init__ = _init_with_param_aliases
    BaseLayerWithLoRA._twinkle_param_aliases = True

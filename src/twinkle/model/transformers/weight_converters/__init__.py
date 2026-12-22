# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ExpertAdapterLayout, WeightConverter
from .deepseek_v4 import DeepSeekV4AscendWeightConverter

WEIGHT_CONVERTERS: dict[str, type[WeightConverter]] = {
    'deepseek_v4': DeepSeekV4AscendWeightConverter,
}


def create_weight_converter(config, model_dir) -> WeightConverter | None:
    """Select this model's rollout converter, if its configuration needs one."""
    cls = WEIGHT_CONVERTERS.get(getattr(config, 'model_type', None))
    if cls is not None and cls.supports_config(config):
        return cls(config, model_dir)
    return None


__all__ = ['ExpertAdapterLayout', 'WeightConverter', 'WEIGHT_CONVERTERS', 'create_weight_converter']

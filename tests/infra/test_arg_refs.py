# Copyright (c) ModelScope Contributors. All rights reserved.

"""Ref scans over a dataclass argument whose field accessor declines to answer (A-2)."""
from dataclasses import dataclass

import pytest

from twinkle.infra._ray.ray_helper import RayHelper


@dataclass
class Config:
    layers: list
    head_dim: int = None


def _config(error):
    """``Config`` whose ``head_dim`` accessor raises ``error``."""

    class Heterogeneous(Config):

        @property
        def head_dim(self):
            raise error('no single head_dim')

        @head_dim.setter
        def head_dim(self, value):
            pass

    return Heterogeneous(layers=[1, 2])


try:
    from transformers.integrations.heterogeneity.configuration_utils import (
        AmbiguousGlobalPerLayerAttributeError,
    )
    # gemma4-style heterogeneous config: the per-layer attribute read off the global config.
    PER_LAYER = [AmbiguousGlobalPerLayerAttributeError]
except ImportError:
    PER_LAYER = []  # this transformers never raises it


@pytest.mark.parametrize('error', [AttributeError, TypeError, NotImplementedError, *PER_LAYER])
def test_field_without_an_answer_is_left_alone(error):
    config = _config(error)
    assert RayHelper.has_ref((config, ), {}) is False
    resolved = RayHelper._resolve_arg_refs(config, {})
    assert resolved is not config and resolved.layers == [1, 2]  # copied field by field, the silent one untouched


@pytest.mark.parametrize('error', [KeyError, RuntimeError])
def test_broken_field_accessor_propagates(error):
    config = _config(error)
    with pytest.raises(error):
        RayHelper._resolve_arg_refs(config, {})
    with pytest.raises(error):
        RayHelper.has_ref((config, ), {})

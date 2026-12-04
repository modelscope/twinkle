# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from twinkle.utils.transformers_utils import (GATED_DELTA_NET_CLASSES, is_gated_delta_net,
                                              iter_gated_delta_net_classes)


def test_registry_matches_exact_class_only():
    hf = pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')

    class Subclass(hf.Qwen3_5GatedDeltaNet):
        pass

    assert is_gated_delta_net(object.__new__(hf.Qwen3_5GatedDeltaNet))
    assert not is_gated_delta_net(object.__new__(Subclass))


def test_iter_yields_only_importable_registered_classes():
    classes = list(iter_gated_delta_net_classes())
    assert {(cls.__module__, cls.__name__) for cls in classes} <= set(GATED_DELTA_NET_CLASSES)
    assert all(is_gated_delta_net(object.__new__(cls)) for cls in classes)

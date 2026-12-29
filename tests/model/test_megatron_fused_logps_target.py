# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.megatron.megatron import _resolve_megatron_fused_logps_target

pytest.importorskip('mcore_bridge')

from mcore_bridge.model.gpt_model import GPTModel as BridgeGPTModel  # noqa: E402
from mcore_bridge.model.hybrid_model import HybridModel as BridgeHybridModel  # noqa: E402
from mcore_bridge.model.mm_gpt_model import MultimodalGPTModel  # noqa: E402


def _make_chunk(cls):
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        task_type='causal_lm',
        mtp_num_layers=0,
        sequence_parallel=False,
        defer_embedding_wgrad_compute=False,
        fp8=None,
        fp4=None,
        use_mup=False)
    model.post_process = True
    model.share_embeddings_and_output_weights = False
    model.output_layer = torch.nn.Linear(8, 16, bias=False)
    return model


def test_resolver_accepts_gpt_and_hybrid_targets():
    for cls in (BridgeGPTModel, BridgeHybridModel):
        target = _make_chunk(cls)
        resolved, reason = _resolve_megatron_fused_logps_target(target)
        assert resolved is target
        assert reason is None


def test_resolver_unwraps_multimodal_and_hybrid_subclasses():
    class _CustomMultimodal(MultimodalGPTModel):
        pass

    hybrid = _make_chunk(BridgeHybridModel)
    for wrapper_cls in (MultimodalGPTModel, _CustomMultimodal):
        wrapper = object.__new__(wrapper_cls)
        torch.nn.Module.__init__(wrapper)
        wrapper.language_model = hybrid
        wrapper.post_process = True
        resolved, reason = _resolve_megatron_fused_logps_target(wrapper)
        assert resolved is hybrid
        assert reason is None


def test_resolver_rejects_mup_output_scaling():
    hybrid = _make_chunk(BridgeHybridModel)
    hybrid.config.use_mup = True
    resolved, reason = _resolve_megatron_fused_logps_target(hybrid)
    assert resolved is None
    assert reason == 'MuP output scaling'


def test_resolver_rejects_hybrid_without_output_processor_support():
    class _LegacyHybrid(BridgeHybridModel):
        supports_output_processor = False

    hybrid = _make_chunk(_LegacyHybrid)
    resolved, reason = _resolve_megatron_fused_logps_target(hybrid)
    assert resolved is None
    assert reason == 'HybridModel output_processor requires megatron-core >= 0.21'

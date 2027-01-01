# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.megatron.megatron import _resolve_megatron_fused_logps_target

pytest.importorskip('mcore_bridge')

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from mcore_bridge.model.gpt_model import GPTModel as BridgeGPTModel  # noqa: E402
from mcore_bridge.model.hybrid_model import HybridModel as BridgeHybridModel  # noqa: E402
from mcore_bridge.model.mm_gpt_model import MultimodalGPTModel  # noqa: E402


def _mcore_supports_output_processor():
    return ('output_processor' in inspect.signature(BridgeGPTModel.forward).parameters
            and 'output_processor' in inspect.signature(BridgeHybridModel.forward).parameters
            and hasattr(BridgeHybridModel, 'supports_output_processor'))


pytestmark = pytest.mark.skipif(
    not _mcore_supports_output_processor(),
    reason='requires mcore-bridge output_processor hook (modelscope/mcore-bridge#310)')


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
        use_mup=False,
        mup_output_mult=1.0,
        # Upstream MegatronModule.__call__ reads this before forward (newer megatron-core
        # releases); 'none' keeps the plain forward path on every supported version.
        cuda_graph_impl='none')
    model.post_process = True
    model.share_embeddings_and_output_weights = False
    model.output_layer = torch.nn.Linear(8, 16, bias=False)
    # The fabricated chunk stands for an output_processor-capable model regardless of the
    # installed megatron-core version (the class attribute tracks upstream >= 0.21); the
    # rejection path is covered by test_resolver_rejects_hybrid_without_output_processor_support.
    model.supports_output_processor = True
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


def test_resolver_unwraps_peft_lora_wrapper():
    hybrid = _make_chunk(BridgeHybridModel)
    wrapper = PeftModel.__new__(PeftModel)
    wrapper.base_model = SimpleNamespace(model=hybrid)
    resolved, reason = _resolve_megatron_fused_logps_target(wrapper)
    assert resolved is hybrid
    assert reason is None

    mm = object.__new__(MultimodalGPTModel)
    torch.nn.Module.__init__(mm)
    mm.language_model = hybrid
    mm.post_process = True
    mm_wrapper = PeftModel.__new__(PeftModel)
    mm_wrapper.base_model = SimpleNamespace(model=mm)
    resolved, reason = _resolve_megatron_fused_logps_target(mm_wrapper)
    assert resolved is hybrid
    assert reason is None


def test_resolver_rejects_lora_on_output_layer():
    class _LoraHead(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Linear(8, 16, bias=False)
            self.lora_A = torch.nn.Parameter(torch.zeros(1, 8))

    hybrid = _make_chunk(BridgeHybridModel)
    hybrid.output_layer = _LoraHead()
    resolved, reason = _resolve_megatron_fused_logps_target(hybrid)
    assert resolved is None
    assert reason == 'LoRA or overridden output_layer'


def test_resolver_accepts_mtp_config_for_non_mtp_passes():
    for cls in (BridgeGPTModel, BridgeHybridModel):
        target = _make_chunk(cls)
        target.config.mtp_num_layers = 1
        resolved, reason = _resolve_megatron_fused_logps_target(target)
        assert resolved is target
        assert reason is None


def test_resolver_rejects_hybrid_without_output_processor_support():
    class _LegacyHybrid(BridgeHybridModel):
        supports_output_processor = False

    hybrid = _make_chunk(_LegacyHybrid)
    hybrid.supports_output_processor = False
    resolved, reason = _resolve_megatron_fused_logps_target(hybrid)
    assert resolved is None
    assert reason == 'HybridModel output_processor requires megatron-core >= 0.21'


def test_resolver_rejects_mup_output_scaling():
    target = _make_chunk(BridgeHybridModel)
    target.config.use_mup = True
    resolved, reason = _resolve_megatron_fused_logps_target(target)
    assert resolved is None
    assert reason == 'MuP output scaling'


def test_resolver_checks_lora_on_tied_embedding():
    class _Embedding(torch.nn.Module):

        def __init__(self, with_lora):
            super().__init__()
            self.word_embeddings = torch.nn.Linear(8, 16, bias=False)
            if with_lora:
                self.word_embeddings.lora_A = torch.nn.Parameter(torch.zeros(1, 8))

    target = _make_chunk(BridgeGPTModel)
    target.share_embeddings_and_output_weights = True
    target.embedding = _Embedding(with_lora=True)
    resolved, reason = _resolve_megatron_fused_logps_target(target)
    assert resolved is None
    assert reason == 'LoRA on tied embedding'

    target.embedding = _Embedding(with_lora=False)
    resolved, reason = _resolve_megatron_fused_logps_target(target)
    assert resolved is target
    assert reason is None

    target.share_embeddings_and_output_weights = False
    target.embedding = _Embedding(with_lora=True)
    resolved, reason = _resolve_megatron_fused_logps_target(target)
    assert resolved is target
    assert reason is None


def test_real_peft_model_forwards_hook_and_supports_disable_adapter():

    class _TinyGPT(BridgeGPTModel):

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.linear = torch.nn.Linear(4, 4)
            self.config = SimpleNamespace(
                task_type='causal_lm',
                mtp_num_layers=0,
                sequence_parallel=False,
                defer_embedding_wgrad_compute=False,
                fp8=None,
                fp4=None,
                use_mup=False,
                mup_output_mult=1.0,
                cuda_graph_impl='none')
            self.post_process = True
            self.share_embeddings_and_output_weights = False
            self.output_layer = torch.nn.Linear(8, 16, bias=False)
            self.calls = []

        def forward(self, x=None, output_processor=None, output_processor_context=None, **kwargs):
            self.calls.append((output_processor, output_processor_context, kwargs))
            return x

    base = _TinyGPT()
    wrapper = get_peft_model(base, LoraConfig(r=2, target_modules=['linear']))
    resolved, reason = _resolve_megatron_fused_logps_target(wrapper)
    assert resolved is base
    assert reason is None

    hook, context = object(), object()
    wrapper(torch.ones(1, 4), output_processor=hook, output_processor_context=context, foo=1)
    assert base.calls[-1] == (hook, context, {'foo': 1})
    with wrapper.disable_adapter():
        wrapper(torch.ones(1, 4), output_processor=hook)
    assert base.calls[-1][0] is hook

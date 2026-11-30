# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T34/T35/T37/T38/T42: the speculative-drafter handoff in the quantized weight sync.

vLLM keeps the drafter (MTP/EAGLE) as a separate module tree; walking its weights on the target
raised KeyError and aborted every quantized MTP sync, and a drafter that is never fed keeps
rolling out with stale weights. Covered here, all on fake module trees (the real FP8 x MTP engine
arm is H06):

* T34 ``_owning_module``: target KeyError / mapper-None retries on the drafter; no drafter ->
  the KeyError propagates (refusing-to-guess contract intact);
* T35 ``is_fp8_weight``: a draft-only FP8 weight is decided on the drafter's LinearBase;
* T37 ``load_quanted_weights``: the drafter receives the SAME materialized quantized stream;
* T38 the quant ``_load_weights`` override: load -> drafter handoff -> target repack order;
* T42 ``feed_drafter`` / ``_load_drafter_weights``: load then repack; None drafter is a no-op.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from twinkle.sampler.vllm_sampler.quant_sync.manager import (_owning_module, is_fp8_weight,
                                                           load_quanted_weights)
from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension


def _fp8_linear():
    from vllm.model_executor.layers.linear import LinearBase
    module = object.__new__(LinearBase)
    torch.nn.Module.__init__(module)
    module.weight = torch.nn.Parameter(torch.empty(2, 2, dtype=torch.float8_e4m3fn), requires_grad=False)
    return module


def _trees():
    target = torch.nn.Module()
    target.model = torch.nn.Module()
    target.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    target.model.layers[0].mlp = torch.nn.Module()
    target.model.layers[0].mlp.gate_up_proj = torch.nn.Linear(4, 4)
    drafter = torch.nn.Module()
    drafter.draft = torch.nn.Module()
    drafter.draft.fc = _fp8_linear()
    return target, drafter


def test_owning_module_retries_the_drafter_on_target_keyerror():
    target, drafter = _trees()
    assert _owning_module('draft.fc.weight', target, drafter) is drafter.draft.fc
    # a name the target owns never reaches the drafter
    assert _owning_module('model.layers.0.mlp.gate_up_proj.weight', target, drafter) \
        is target.model.layers[0].mlp.gate_up_proj


def test_owning_module_without_a_drafter_propagates_the_keyerror():
    target, _ = _trees()
    with pytest.raises(KeyError, match='Cannot resolve parameter'):
        _owning_module('draft.fc.weight', target, None)


def test_owning_module_retries_when_the_target_mapper_drops_the_name():
    target, drafter = _trees()
    target.hf_to_vllm_mapper = SimpleNamespace(_map_name=lambda name: None)
    assert _owning_module('draft.fc.weight', target, drafter) is drafter.draft.fc


def test_is_fp8_weight_decides_a_draft_only_weight_on_the_drafter():
    target, drafter = _trees()
    assert is_fp8_weight('draft.fc.weight', target, drafter=drafter) is True
    # without the drafter the same lookup refuses loudly, never "not FP8"
    # (a fresh name: the decided one above is cached in _quant_state.fp8_param_names)
    with pytest.raises(KeyError):
        is_fp8_weight('draft.other.weight', target)


class _RecordingModel(torch.nn.Module):

    def __init__(self, events, label):
        super().__init__()
        self.events = events
        self.label = label
        self.received = None

    def load_weights(self, weights):
        self.received = weights
        self.events.append(f'{self.label}.load')
        return set()

    def _pack_conv_weights(self):
        self.events.append(f'{self.label}.pack')


def test_load_quanted_weights_feeds_the_drafter_the_same_stream():
    events = []
    target = _RecordingModel(events, 'target')
    target.model = torch.nn.Module()
    target.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    target.model.layers[0].mlp = torch.nn.Module()
    target.model.layers[0].mlp.gate_up_proj = torch.nn.Linear(4, 4)
    drafter = _RecordingModel(events, 'drafter')
    weight = torch.randn(4, 4, dtype=torch.bfloat16)
    stream = [('model.layers.0.mlp.gate_up_proj.weight', weight)]
    load_quanted_weights(iter(stream), target, SimpleNamespace(weight_block_size=[128, 128]),
                         drafter=drafter)
    assert events == ['target.load', 'drafter.load', 'drafter.pack']
    # one materialized stream, handed to both sides (non-FP8 weights pass through verbatim)
    assert target.received is drafter.received
    assert list(target.received) == stream


def test_feed_drafter_loads_then_repacks_and_none_is_a_noop():
    events = []
    drafter = _RecordingModel(events, 'drafter')
    weights = [('draft.fc.weight', torch.zeros(2, 2))]
    TwinkleWorkerExtension.feed_drafter(drafter, weights)
    assert events == ['drafter.load', 'drafter.pack']
    assert drafter.received is weights
    TwinkleWorkerExtension.feed_drafter(None, weights)  # no drafter: nothing happens
    assert events == ['drafter.load', 'drafter.pack']


def test_load_drafter_weights_delegates_through_the_resolved_drafter():
    events = []
    drafter = _RecordingModel(events, 'drafter')
    worker = object.__new__(TwinkleWorkerExtension)
    worker.model_runner = SimpleNamespace(drafter=SimpleNamespace(model=drafter))
    weights = [('draft.fc.weight', torch.zeros(2, 2))]
    worker._load_drafter_weights(weights)
    assert events == ['drafter.load', 'drafter.pack']
    # an n-gram proposer (no loadable model) is a legitimate no-op
    worker.model_runner = SimpleNamespace(drafter=SimpleNamespace(model=None))
    worker._load_drafter_weights(weights)
    assert events == ['drafter.load', 'drafter.pack']


def test_quant_load_weights_repacks_the_target_after_the_drafter_handoff():
    from twinkle.sampler.vllm_sampler.quant_sync.worker_extension import QuantSyncWorkerExtension

    events = []
    target = _RecordingModel(events, 'target')
    target.model = torch.nn.Module()
    target.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    target.model.layers[0].mlp = torch.nn.Module()
    target.model.layers[0].mlp.gate_up_proj = torch.nn.Linear(4, 4)
    drafter = _RecordingModel(events, 'drafter')
    worker = object.__new__(QuantSyncWorkerExtension)
    worker._quant_reload_state = {}
    worker.model_runner = SimpleNamespace(
        model=target,
        drafter=SimpleNamespace(model=drafter),
        vllm_config=SimpleNamespace(
            quant_config=SimpleNamespace(weight_block_size=[128, 128]),
            model_config=SimpleNamespace(dtype=torch.bfloat16, model='fake/model')))
    weight = torch.randn(4, 4, dtype=torch.bfloat16)
    worker._load_weights([('model.layers.0.mlp.gate_up_proj.weight', weight)],
                         peft_config=None, base_sync_done=False)
    assert events == ['target.load', 'drafter.load', 'drafter.pack', 'target.pack']

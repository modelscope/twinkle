# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T32: a seeded generate snapshots/restores EVERY device's RNG, not just the current one.

``torch.manual_seed`` is process-global and reseeds every visible device; restoring only the
current device leaves the OTHER devices reseeded -- silently broken reproducibility for every
later consumer. Both changed call sites (``_generate_batch`` and ``generate_stream``) are driven
through the real engine with a tiny recording model; the CUDA RNG API is a recording boundary
(no card is touched: ``is_available`` is faked True and every rng entry is a recorder, so even a
reverted implementation cannot reach real CUDA).
"""
from __future__ import annotations

import asyncio

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from transformers import PreTrainedTokenizerFast

from twinkle.data_format.sampling import SamplingParams
from twinkle.sampler.transformers_sampler.transformers_engine import TransformersEngine


def _tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordPiece({'[PAD]': 0, '[EOS]': 1, 'a': 2, 'b': 3}, unk_token='[PAD]')),
        pad_token='[PAD]', eos_token='[EOS]')


class _RecordingModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(16, 4)

    def generate(self, input_ids=None, **kwargs):
        streamer = kwargs.get('streamer')
        if streamer is not None:
            streamer.on_finalized_text('ab', stream_end=True)
        new = torch.full((input_ids.shape[0], 2), 2, dtype=torch.long)
        return torch.cat([input_ids, new], dim=1)


@pytest.fixture
def fake_cuda_rng(monkeypatch):
    """Every torch.cuda rng entry becomes a recorder; no CUDA call can escape this fixture."""
    states = [torch.ByteTensor([1, 2, 3]), torch.ByteTensor([4, 5, 6])]
    record = {'get_all': 0, 'set_all': [], 'get_current': 0, 'set_current': []}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: record.__setitem__('get_all', record['get_all'] + 1) or states)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda s: record['set_all'].append(s))
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda *a, **k: record.__setitem__('get_current', record['get_current'] + 1) or states[0])
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda *a, **k: record['set_current'].append(a))
    return states, record


def test_seeded_generate_batch_restores_all_device_rng(fake_cuda_rng):
    states, record = fake_cuda_rng
    engine = TransformersEngine('x', model=_RecordingModel(), tokenizer=_tokenizer())
    cpu_before = torch.get_rng_state().clone()
    engine._generate_batch([[2, 3]], SamplingParams(seed=7, max_tokens=2), num_samples=1,
                           want_logprobs=False, include_prompt_logprobs=False,
                           topk_prompt_logprobs=0, extra_model_inputs={}, passthrough={})
    assert record['get_all'] == 1
    assert record['set_all'] == [states], 'the all-devices snapshot must be restored verbatim'
    assert record['get_current'] == 0 and record['set_current'] == [], \
        'the current-device-only helper is checkpoint semantics, not seeded-generate semantics'
    assert torch.equal(torch.get_rng_state(), cpu_before)


def test_seeded_generate_stream_restores_all_device_rng(fake_cuda_rng):
    states, record = fake_cuda_rng
    engine = TransformersEngine('x', model=_RecordingModel(), tokenizer=_tokenizer())
    cpu_before = torch.get_rng_state().clone()

    async def consume():
        return [(delta, meta) async for delta, meta in engine.generate_stream([2, 3], SamplingParams(seed=7, max_tokens=2))]

    deltas = asyncio.run(consume())
    assert deltas and deltas[-1][1] in ('stop', 'length')
    assert record['get_all'] == 1
    assert record['set_all'] == [states]
    assert record['get_current'] == 0 and record['set_current'] == []
    assert torch.equal(torch.get_rng_state(), cpu_before)

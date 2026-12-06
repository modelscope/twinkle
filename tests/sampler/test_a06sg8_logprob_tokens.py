# Copyright (c) ModelScope Contributors. All rights reserved.
"""A-06 a06sg8: chat-path logprobs plumbing + sglang stream-to-queue bridge.

Two product gaps found by the a06sg7 sglang_lora fidelity probe (n_compared_tokens=0) and
the a06sg7 sglang_stream cell (HTTP 200, 0 deltas):

1. The gateway forwarded ``logprobs``/``top_logprobs`` into sampling_params and the sampler
   computed per-token logprobs, but ``translate_response`` never emitted ``choices[i].logprobs``
   -- the evidence was dropped at the OpenAI boundary. Fix: backends carry the decoded token
   pieces (``SampledSequence.logprob_tokens`` / ``SampledSequenceModel.logprob_tokens``) and the
   gateway builds OpenAI ``logprobs.content`` from them.
2. ``SGLangSampler`` lacked ``sample_stream_to_queue`` (vLLM/mock/transformers-server all have
   it), so the server's /twinkle/sample_stream route died with AttributeError inside the stream
   job and the client saw one error chunk, zero deltas. Fix: declare it, mirroring vLLMSampler.

Zero-card: no engine is instantiated; sglang metadata dicts / vLLM Logprob stand-ins are plain
Python objects exercising the real extraction/translation code.
"""
from __future__ import annotations
from types import SimpleNamespace

import pytest
from twinkle_server.gateway.openai_bridge import _chat_logprobs, translate_chat_request, translate_response

from twinkle.data_format.sampling import SampledSequence, SampleResponse
from twinkle.protocol.types import sampler as sampler_types
from twinkle.sampler.sglang_sampler.sglang_engine import SGLangEngine
from twinkle.sampler.vllm_sampler.vllm_engine import _logprob_text

# ---------- sglang engine: logprobs + aligned token pieces ------------------ #

_META_K1 = {'output_token_logprobs': [(-0.1, 5, 'Hello'), (-0.2, 7, ' world')]}
_META_K3 = {
    'output_token_logprobs': [(-0.1, 5, 'Hello'), (-0.2, 7, ' world')],
    'output_top_logprobs': [
        [(-0.1, 5, 'Hello'), (-0.5, 9, 'Hi'), (-0.9, 3, 'Hey')],
        [(-0.2, 7, ' world'), (-0.4, 8, ' there')],
    ],
}


class TestSGLangLogprobTokens:

    def test_k1_sampled_only(self):
        lps, texts = SGLangEngine._sequence_logprobs_and_tokens(_META_K1, [5, 7], 1)
        assert lps == [[(5, -0.1)], [(7, -0.2)]]
        assert texts == [['Hello'], [' world']]

    def test_k3_alternatives_exclude_sampled_and_keep_order(self):
        lps, texts = SGLangEngine._sequence_logprobs_and_tokens(_META_K3, [5, 7], 3)
        assert lps == [[(5, -0.1), (9, -0.5), (3, -0.9)], [(7, -0.2), (8, -0.4)]]
        assert texts == [['Hello', 'Hi', 'Hey'], [' world', ' there']]
        # entry-for-entry alignment is the contract the gateway relies on
        assert all(len(a) == len(b) for a, b in zip(lps, texts, strict=True))

    def test_wrapper_matches_combined(self):
        assert SGLangEngine._sequence_logprobs(_META_K3, [5, 7], 3) == \
            SGLangEngine._sequence_logprobs_and_tokens(_META_K3, [5, 7], 3)[0]

    def test_not_requested(self):
        assert SGLangEngine._sequence_logprobs_and_tokens(_META_K1, [5, 7], None) == (None, None)

    def test_empty_meta(self):
        assert SGLangEngine._sequence_logprobs_and_tokens({}, [], 1) == (None, None)

    def test_misaligned_raises(self):
        with pytest.raises(RuntimeError, match='align'):
            SGLangEngine._sequence_logprobs_and_tokens(_META_K1, [5], 1)

    def test_missing_text_falls_back_to_id_string(self):
        meta = {'output_token_logprobs': [(-0.1, 5)]}
        lps, texts = SGLangEngine._sequence_logprobs_and_tokens(meta, [5], 1)
        assert lps == [[(5, -0.1)]]
        assert texts == [['5']]


# ---------- vllm engine: decoded piece helper ------------------------------- #


class TestVLLMLogprobText:

    def test_decoded_token_used(self):
        assert _logprob_text(SimpleNamespace(decoded_token='Hello', logprob=-0.1), 5) == 'Hello'

    def test_none_decoded_token_falls_back(self):
        assert _logprob_text(SimpleNamespace(decoded_token=None, logprob=-0.1), 5) == '5'

    def test_missing_attribute_falls_back(self):
        assert _logprob_text(SimpleNamespace(logprob=-0.1), 5) == '5'


# ---------- gateway: OpenAI logprobs.content -------------------------------- #


def _seq(logprobs=None, logprob_tokens=None, tokens=(5, 7)):
    return {
        'stop_reason': 'length',
        'tokens': list(tokens),
        'logprobs': logprobs,
        'logprob_tokens': logprob_tokens,
        'decoded': 'Hello world',
    }


def _resp(seq):
    return {'samples': [{'sequences': [seq], 'prompt_token_ids': [1, 2]}]}


class TestChatLogprobs:

    def test_request_side_mapping_unchanged(self):
        req, _ = translate_chat_request({
            'model': 'm',
            'messages': [{'role': 'user', 'content': 'hi'}],
            'logprobs': True,
            'top_logprobs': 1,
        })
        assert req['sampling_params']['logprobs'] == 1

    def test_content_with_token_pieces(self):
        seq = _seq(logprobs=[[(5, -0.1)], [(7, -0.2)]], logprob_tokens=[['Hello'], [' world']])
        out = translate_response(_resp(seq), 'm', 'chatcmpl-x')
        lp = out['choices'][0]['logprobs']
        assert [c['token'] for c in lp['content']] == ['Hello', ' world']
        assert [c['logprob'] for c in lp['content']] == [-0.1, -0.2]
        assert lp['content'][0]['bytes'] == list(b'Hello')
        assert lp['content'][0]['top_logprobs'] == [{'token': 'Hello', 'logprob': -0.1,
                                                    'bytes': list(b'Hello')}]

    def test_topk_alternatives_in_order(self):
        seq = _seq(logprobs=[[(5, -0.1), (9, -0.5)]], logprob_tokens=[['Hello', 'Hi']])
        content = _chat_logprobs(seq)['content']
        assert content[0]['token'] == 'Hello'
        assert [e['token'] for e in content[0]['top_logprobs']] == ['Hello', 'Hi']

    def test_no_token_pieces_falls_back_to_id_string(self):
        seq = _seq(logprobs=[[(5, -0.1)]])
        entry = _chat_logprobs(seq)['content'][0]
        assert entry['token'] == '5'
        assert entry['bytes'] is None
        assert entry['logprob'] == -0.1

    def test_not_requested_is_null(self):
        out = translate_response(_resp(_seq()), 'm')
        assert out['choices'][0]['logprobs'] is None

    def test_none_row_skipped(self):
        seq = _seq(logprobs=[None, [(7, -0.2)]], logprob_tokens=[None, [' world']])
        content = _chat_logprobs(seq)['content']
        assert [c['token'] for c in content] == [' world']

    def test_wire_tuples_as_lists(self):
        # JSON turns the (id, logprob) tuples into lists; the gateway must accept both
        seq = _seq(logprobs=[[[5, -0.1]]], logprob_tokens=[['Hello']])
        assert _chat_logprobs(seq)['content'][0]['logprob'] == -0.1


# ---------- protocol + server passthrough ----------------------------------- #


class TestWirePassthrough:

    def test_protocol_model_roundtrip(self):
        m = sampler_types.SampledSequenceModel(stop_reason='length', tokens=[5],
                                               logprobs=[[(5, -0.1)]], logprob_tokens=[['Hello']])
        back = sampler_types.SampledSequenceModel.model_validate(m.model_dump())
        assert back.logprob_tokens == [['Hello']]

    def test_protocol_default_none(self):
        m = sampler_types.SampledSequenceModel(stop_reason='length', tokens=[5])
        assert m.logprob_tokens is None

    def test_to_sample_response_models_carries_tokens(self):
        from twinkle_server.sampler.twinkle_handlers import _to_sample_response_models
        resp = SampleResponse(sequences=[
            SampledSequence(stop_reason='length', tokens=[5], logprobs=[[(5, -0.1)]],
                            logprob_tokens=[['Hello']]),
            SampledSequence(stop_reason='length', tokens=[7], logprobs=[[(7, -0.2)]]),
        ])
        models = _to_sample_response_models([resp])
        assert models[0].sequences[0].logprob_tokens == [['Hello']]
        assert models[0].sequences[1].logprob_tokens is None


# ---------- sglang stream bridge -------------------------------------------- #


class TestSGLangStreamBridge:

    def test_sglang_declares_sample_stream_to_queue(self):
        from twinkle.sampler import SGLangSampler
        assert hasattr(SGLangSampler, 'sample_stream_to_queue')

    def test_bridge_delegates_to_stream_to_queue(self, monkeypatch):
        import twinkle.utils.streaming as streaming
        from twinkle.sampler import SGLangSampler
        seen = {}

        def fake(sampler, queue, inputs, sampling_params=None, adapter_name='', adapter_path=None):
            seen.update(sampler=sampler, queue=queue, inputs=inputs, adapter_name=adapter_name)

        monkeypatch.setattr(streaming, 'stream_to_queue', fake)
        marker = object()
        SGLangSampler.sample_stream_to_queue(marker, 'q', {'input_ids': [1]}, adapter_name='a')
        assert seen['sampler'] is marker and seen['queue'] == 'q' and seen['adapter_name'] == 'a'

    def test_server_async_backend_inherits_bridge(self):
        from twinkle_server.sampler.backends.sglang_async import ServerSGLangSampler
        assert hasattr(ServerSGLangSampler, 'sample_stream_to_queue')

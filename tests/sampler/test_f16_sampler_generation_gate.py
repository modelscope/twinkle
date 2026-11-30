# Copyright (c) ModelScope Contributors. All rights reserved.
"""F16(b) / T05-2: encode / sample_stream must hold the generation gate like sample does.

U4_report.md T05-2 (gap_20261129): four entries (SGLang encode/sample_stream, vLLM
encode/sample_stream) did not hold ``_gate().read()``, so a weight-sync pause neither waited for
them nor held new calls -- weights could be swapped under a running pooling forward or stream.

Oracle (gate semantics, independent of the engine): after ``_gate().pause()``, a child thread
calling the entry must NOT reach the engine within ``join(0.3)``; after ``resume()`` it returns.
The engine is the row-prescribed ``SimpleNamespace`` + ``AsyncMock`` stand-in (the gate is the
product path under test, not a model). Controls: SGLang ``sample`` and Transformers
``sample_stream`` already held the gate and must keep holding it.

Reverse control: drop the ``with self._gate().read():`` hold from one entry -> the engine is called
during the pause -> RED; restore -> GREEN.
"""
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from twinkle.data_format import PoolingResponse, SampleResponse
from twinkle.data_format.sampling import SampledSequence
from twinkle.sampler.base import Sampler
from twinkle.sampler.sglang_sampler.sglang_sampler import SGLangSampler
from twinkle.sampler.transformers_sampler.transformers_sampler import TransformersSampler
from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler

FEAT = {'input_ids': [1, 2, 3]}


def _bare(cls):
    """The row's construction: no engine build, just the Sampler shell + its background loop."""
    inst = object.__new__(cls)
    Sampler.__init__(inst)
    inst._start_async_loop()
    return inst


def _engine(inst):
    calls = []

    async def generate_stream(*args, **kwargs):
        calls.append('generate_stream')
        yield ('x', None)
        yield ('y', 'stop')

    sample_response = SampleResponse(sequences=[SampledSequence(stop_reason='length', tokens=[4])],
                                     prompt_token_ids=list(FEAT['input_ids']))
    inst.engine = SimpleNamespace(
        sample=AsyncMock(return_value=sample_response),
        encode=AsyncMock(return_value=PoolingResponse(data=[0.5])),
        generate_stream=generate_stream,
    )
    inst._engine_calls = calls
    return inst.engine


def _invoke(inst, method):
    if method == 'encode':
        return inst.encode(dict(FEAT))
    if method == 'sample':
        return inst.sample(dict(FEAT), token_only=True)
    if method == 'sample_stream':
        return list(inst.sample_stream(dict(FEAT)))
    raise AssertionError(method)


def _engine_was_called(inst, method):
    if method == 'encode':
        return inst.engine.encode.await_count > 0
    if method == 'sample':
        return inst.engine.sample.await_count > 0
    return len(inst._engine_calls) > 0


@pytest.mark.parametrize('cls,method', [
    (SGLangSampler, 'encode'),
    (SGLangSampler, 'sample_stream'),
    (vLLMSampler, 'encode'),
    (vLLMSampler, 'sample_stream'),
    # controls: entries that already held the gate
    (SGLangSampler, 'sample'),
    (TransformersSampler, 'sample_stream'),
], ids=['sglang-encode', 'sglang-stream', 'vllm-encode', 'vllm-stream',
        'sglang-sample-control', 'transformers-stream-control'])
def test_pause_holds_entry_until_resume(cls, method):
    inst = _bare(cls)
    if cls is TransformersSampler:
        inst.model = None  # the engine-backed stream branch, not a model facade
    _engine(inst)
    gate = inst._gate()
    gate.pause()
    outcome = {}

    def call():
        try:
            outcome['result'] = _invoke(inst, method)
        except BaseException as exc:  # noqa: BLE001 -- surfaced as the test failure below
            outcome['error'] = exc

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    try:
        thread.join(0.3)
        assert thread.is_alive(), f'{cls.__name__}.{method} returned during a pause'
        assert not _engine_was_called(inst, method), (
            f'{cls.__name__}.{method} reached the engine while the gate was paused')
        gate.resume()
        thread.join(10)
        assert not thread.is_alive(), f'{cls.__name__}.{method} did not return after resume'
        assert 'error' not in outcome, outcome.get('error')
        assert _engine_was_called(inst, method)
        assert outcome['result'] is not None
    finally:
        gate.resume()
        thread.join(10)
        inst._async_loop.call_soon_threadsafe(inst._async_loop.stop)

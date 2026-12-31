# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from twinkle.sampler.sglang_sampler import sglang_engine


@dataclass
class _UpdateRequest:
    serialized_named_tensors: list
    load_format: str | None = None
    flush_cache: bool = True


def _engine(monkeypatch, sessions):
    names = ['sglang', 'sglang.srt', 'sglang.srt.managers', 'sglang.srt.managers.io_struct',
             'sglang.srt.utils', 'sglang.srt.utils.patch_torch']
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, module)
    io_struct = modules['sglang.srt.managers.io_struct']
    io_struct.UpdateWeightsFromTensorReqInput = _UpdateRequest
    modules['sglang.srt.utils'].MultiprocessingSerializer = SimpleNamespace(serialize=lambda named: named)
    modules['sglang.srt.utils.patch_torch'].monkey_patch_torch_reductions = lambda: None
    # Use real CPU tensors; selecting the staging device must not call CUDA APIs.
    monkeypatch.setattr(sglang_engine.Platform, 'get_local_device', lambda: 'cpu')

    events = []
    manager = SimpleNamespace(
        update_weights_from_tensor=AsyncMock(side_effect=lambda *args: events.append('update') or (True, 'ok')),
        flush_cache=AsyncMock(return_value=True))
    if sessions:
        io_struct.BeginWeightUpdateReqInput = type('BeginWeightUpdateReqInput', (), {})
        io_struct.EndWeightUpdateReqInput = type('EndWeightUpdateReqInput', (), {})
        manager.begin_weight_update = AsyncMock(side_effect=lambda *args: events.append('begin') or (True, 'ok'))
        manager.end_weight_update = AsyncMock(side_effect=lambda *args: events.append('end') or (True, 'ok'))
    engine = object.__new__(sglang_engine.SGLangEngine)
    engine.engine = SimpleNamespace(tokenizer_manager=manager)
    engine.tensor_parallel_size = 2
    return engine, manager, events


@pytest.mark.parametrize('sessions', [False, True], ids=['legacy', 'sessions'])
def test_tensor_update_supports_both_sglang_apis(monkeypatch, sessions):
    engine, manager, events = _engine(monkeypatch, sessions)
    weight = torch.arange(4, dtype=torch.float32)
    asyncio.run(engine._flush_bucket([('weight', weight)], flush_cache=True, load_format='custom.loader'))
    assert events == (['begin', 'update', 'end'] if sessions else ['update'])
    request, context = manager.update_weights_from_tensor.call_args.args
    assert context is None
    assert request.flush_cache is True
    assert request.load_format == 'custom.loader'
    assert len(request.serialized_named_tensors) == 2
    for payload in request.serialized_named_tensors:
        assert payload[0][0] == 'weight'
        torch.testing.assert_close(payload[0][1], weight)


@pytest.mark.parametrize('device', ['npu:1', 'cuda:2'])
def test_tensor_update_stages_on_the_platform_device(monkeypatch, device):
    engine, manager, _ = _engine(monkeypatch, False)
    staged_on = []

    class Weight:
        def detach(self):
            return self

        def to(self, target):
            staged_on.append(target)
            return self

    def no_cuda():
        raise AssertionError('Weight staging must use the platform device, not CUDA directly')

    monkeypatch.setattr(sglang_engine.Platform, 'get_local_device', lambda: device)
    monkeypatch.setattr(sglang_engine, 'torch', SimpleNamespace(
        device=lambda value: value, cuda=SimpleNamespace(current_device=no_cuda)))
    asyncio.run(engine._flush_bucket([('weight', Weight())], flush_cache=False))
    assert staged_on == [device]
    manager.update_weights_from_tensor.assert_awaited_once()


@pytest.mark.parametrize('sessions', [False, True], ids=['legacy', 'sessions'])
def test_rejected_tensor_update_is_reported(monkeypatch, sessions):
    engine, manager, _ = _engine(monkeypatch, sessions)
    manager.update_weights_from_tensor.side_effect = None
    manager.update_weights_from_tensor.return_value = (False, 'bad shape')
    with pytest.raises(RuntimeError, match='bad shape'):
        asyncio.run(engine._flush_bucket([('weight', torch.ones(1))], flush_cache=False))
    if sessions:
        manager.end_weight_update.assert_awaited_once()


def test_session_is_closed_when_loading_raises(monkeypatch):
    engine, manager, _ = _engine(monkeypatch, True)
    manager.update_weights_from_tensor.side_effect = ValueError('load failed')
    with pytest.raises(ValueError, match='load failed'):
        asyncio.run(engine._flush_bucket([('weight', torch.ones(1))], flush_cache=False))
    manager.end_weight_update.assert_awaited_once()


def test_rejected_session_does_not_load_weights(monkeypatch):
    engine, manager, _ = _engine(monkeypatch, True)
    manager.begin_weight_update.side_effect = None
    manager.begin_weight_update.return_value = (False, 'cannot begin')
    with pytest.raises(RuntimeError, match='cannot begin'):
        asyncio.run(engine._flush_bucket([('weight', torch.ones(1))], flush_cache=False))
    manager.update_weights_from_tensor.assert_not_awaited()
    manager.end_weight_update.assert_not_awaited()


def test_rejected_session_close_is_reported(monkeypatch):
    engine, manager, _ = _engine(monkeypatch, True)
    manager.end_weight_update.side_effect = None
    manager.end_weight_update.return_value = (False, 'cannot end')
    with pytest.raises(RuntimeError, match='cannot end'):
        asyncio.run(engine._flush_bucket([('weight', torch.ones(1))], flush_cache=False))


@pytest.mark.parametrize('sessions', [False, True], ids=['legacy', 'sessions'])
@pytest.mark.parametrize('short_tail', [False, True])
def test_bucketed_update_flushes_cache_once(monkeypatch, sessions, short_tail):
    engine, manager, _ = _engine(monkeypatch, sessions)
    weights = {'first': torch.ones(1 << 18), 'second': torch.zeros(3 if short_tail else 1 << 18)}
    asyncio.run(engine.update_weights(weights, bucket_size_mb=1))
    requests = [call.args[0] for call in manager.update_weights_from_tensor.await_args_list]
    assert [request.flush_cache for request in requests] == [False, short_tail]
    assert manager.flush_cache.await_count == (0 if short_tail else 1)


@pytest.mark.parametrize('sessions', [False, True], ids=['legacy', 'sessions'])
@pytest.mark.parametrize('async_source', [False, True], ids=['sync', 'async'])
def test_bucketed_update_preserves_reused_transport_buffer(monkeypatch, sessions, async_source):
    engine, manager, _ = _engine(monkeypatch, sessions)
    loaded = {}

    async def load(request, context):
        # Snapshot what a TP worker loads at this call, before the next transport receive.
        for name, tensor in request.serialized_named_tensors[0]:
            loaded[name] = tensor.clone()
        return True, 'ok'

    manager.update_weights_from_tensor.side_effect = load
    # Four 0.75 MiB weights fill the transport's 3 MiB buffer. The SGLang bucket flushes
    # after three weights (>= 2 MiB), retaining the fourth across the next receive.
    elements = 3 * (1 << 16)
    buffer = torch.empty(4, elements)

    def received():
        for batch in range(2):
            for index in range(4):
                buffer[index].fill_(4 * batch + index + 1)
            for index in range(4):
                yield f'weight_{4 * batch + index + 1}', buffer[index]

    async def received_async():
        for item in received():
            yield item

    source = received_async() if async_source else received()
    asyncio.run(engine.update_weights(source, bucket_size_mb=2))
    assert len(loaded) == 8
    for index in range(1, 9):
        torch.testing.assert_close(loaded[f'weight_{index}'], torch.full((elements,), float(index)))


def test_atomic_group_assembler_keeps_interleaved_members_together():
    from twinkle.sampler.sglang_sampler.weight_sync import AtomicGroupSpec, assemble_atomic_units

    specs = (AtomicGroupSpec('pair', ('.a', '.b')),)
    items = [('x.a', 1), ('y.a', 2), ('x.b', 3), ('other', 4), ('y.b', 5)]
    units = list(assemble_atomic_units(items, specs))
    assert [[name for name, _ in unit] for unit in units] == [
        ['x.a', 'x.b'],
        ['other'],
        ['y.a', 'y.b'],
    ]


def test_atomic_group_assembler_rejects_incomplete_and_duplicate_groups():
    from twinkle.sampler.sglang_sampler.weight_sync import AtomicGroupSpec, AtomicUnitAssembler

    specs = (AtomicGroupSpec('pair', ('.a', '.b')),)
    assembler = AtomicUnitAssembler(specs)
    assert assembler.add('x.a', 1) is None
    with pytest.raises(ValueError, match='incomplete'):
        assembler.finish()

    assembler = AtomicUnitAssembler(specs)
    assert assembler.add('x.a', 1) is None
    with pytest.raises(ValueError, match='duplicate'):
        assembler.add('x.a', 2)


def test_atomic_group_specs_covers_deepseek_fused_pairs():
    from twinkle.sampler.sglang_sampler.weight_sync import atomic_group_specs

    config = SimpleNamespace(model_type='deepseek_v4', q_lora_rank=128)
    keys = {spec.key for spec in atomic_group_specs(config)}
    assert {'self_attn_wqkv_a', 'self_attn_compressor', 'self_attn_q_lora_a_weight'} <= keys


def test_atomic_group_specs_covers_glm5_q_lora_pair():
    from twinkle.sampler.sglang_sampler.weight_sync import atomic_group_specs

    config = SimpleNamespace(model_type='glm5_next',
                             text_config=SimpleNamespace(model_type='glm5_next_text', q_lora_rank=1536))
    specs = {spec.key: spec.suffixes for spec in atomic_group_specs(config)}
    assert specs['self_attn_q_lora_a_weight'] == ('.self_attn.q_a_proj.weight',
                                                 '.self_attn.kv_a_proj_with_mqa.weight')
    assert specs['self_attn_q_lora_a_weight_scale_inv'] == (
        '.self_attn.q_a_proj.weight_scale_inv', '.self_attn.kv_a_proj_with_mqa.weight_scale_inv')


def test_atomic_group_specs_empty_for_qwen3_moe():
    from twinkle.sampler.sglang_sampler.weight_sync import atomic_group_specs

    config = SimpleNamespace(model_type='qwen3_moe', text_config=SimpleNamespace(model_type='qwen3_moe'))
    assert atomic_group_specs(config) == ()


def test_weight_update_session_brackets_begin_and_end_once(monkeypatch):
    from twinkle.sampler.sglang_sampler.weight_sync import WeightUpdateSession

    _, manager, events = _engine(monkeypatch, True)

    async def run():
        session = WeightUpdateSession(manager)
        await session.open()
        await session.open()
        await session.close()
        await session.close()

    asyncio.run(run())
    assert events == ['begin', 'end']
    manager.begin_weight_update.assert_awaited_once()
    manager.end_weight_update.assert_awaited_once()


def test_weight_update_session_surfaces_refused_begin(monkeypatch):
    from twinkle.sampler.sglang_sampler.weight_sync import WeightUpdateSession

    _, manager, _ = _engine(monkeypatch, True)
    manager.begin_weight_update.side_effect = None
    manager.begin_weight_update.return_value = (False, 'cannot begin')
    with pytest.raises(RuntimeError, match='cannot begin'):
        asyncio.run(WeightUpdateSession(manager).open())
    manager.end_weight_update.assert_not_awaited()


def test_weight_update_session_close_can_retry_after_failure(monkeypatch):
    from twinkle.sampler.sglang_sampler.weight_sync import WeightUpdateSession

    _, manager, _ = _engine(monkeypatch, True)
    manager.end_weight_update.side_effect = [RuntimeError('end failed'), (True, 'ok')]

    async def run():
        session = WeightUpdateSession(manager)
        await session.open()
        with pytest.raises(RuntimeError, match='end failed'):
            await session.close()
        assert session._opened
        await session.close()
        assert not session._opened
        await session.close()

    asyncio.run(run())
    assert manager.end_weight_update.await_count == 2


def test_delta_update_emits_round_markers(monkeypatch):
    from twinkle.checkpoint_engine.delta.rollout.sglang_loader import LOADER_FQN
    from twinkle.sampler.sglang_sampler.weight_sync import DELTA_STREAM_END_MARKER, DELTA_STREAM_START_MARKER

    engine, manager, _ = _engine(monkeypatch, True)
    requests = []

    async def load(request, context):
        requests.append(([name for name, _ in request.serialized_named_tensors[0]], request.load_format,
                         request.flush_cache))
        return True, 'ok'

    manager.update_weights_from_tensor.side_effect = load
    flushes = [([('a', torch.ones(1))], False), ([('b', torch.ones(1))], True)]
    asyncio.run(engine.update_weights_delta(flushes))
    assert requests == [([DELTA_STREAM_START_MARKER, 'a'], LOADER_FQN, False),
                        (['b', DELTA_STREAM_END_MARKER], LOADER_FQN, True)]


def _fake_generate_io(monkeypatch, req_cls):
    names = ['sglang', 'sglang.srt', 'sglang.srt.managers', 'sglang.srt.managers.io_struct']
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, module)
    modules['sglang.srt.managers.io_struct'].GenerateReqInput = req_cls
    sglang_engine._generate_request_field_names.cache_clear()


@dataclass
class _OldGenerateReqInput:
    # Pre-return_prompt_token_ids SGLang: the field is absent and unknown kwargs are rejected.
    sampling_params: dict
    input_ids: list | None = None
    text: str | None = None
    return_logprob: bool = False
    logprob_start_len: int = -1
    top_logprobs_num: int = 0
    stream: bool = False
    rid: str | None = None
    image_data: object = None
    lora_path: str | None = None


@dataclass
class _NewGenerateReqInput(_OldGenerateReqInput):
    return_prompt_token_ids: bool = False


@pytest.mark.parametrize(('req_cls', 'expect_field'), [(_OldGenerateReqInput, False), (_NewGenerateReqInput, True)],
                         ids=['old_sglang', 'new_sglang'])
def test_generate_request_gates_return_prompt_token_ids(monkeypatch, req_cls, expect_field):
    from twinkle.data_format.sampling import SamplingParams
    _fake_generate_io(monkeypatch, req_cls)
    try:
        engine = object.__new__(sglang_engine.SGLangEngine)
        engine.synced_lora_name = None
        request = engine._generate_request([1, 2, 3], SamplingParams())
        assert request.input_ids == [1, 2, 3]
        if expect_field:
            assert request.return_prompt_token_ids is True
        else:
            # Old SGLang must not receive the unknown field (its dataclass would raise TypeError).
            assert not hasattr(request, 'return_prompt_token_ids')
    finally:
        sglang_engine._generate_request_field_names.cache_clear()


def test_prompt_token_ids_fallback_recovers_media_expanded_ids():
    # Old SGLang without return_prompt_token_ids: outputs carry no prompt_token_ids, but the input
    # logprobs reveal the media-expanded ids (longer than the requested text ids).
    engine = object.__new__(sglang_engine.SGLangEngine)
    outputs = [{'meta_info': {}}]
    requested_ids = [1, 2, 3]
    first_meta = {'input_token_logprobs': [(None, 11, None), (-0.5, 12, 'a'), (-0.1, 13, 'b'),
                                           (-0.2, 14, 'c'), (-0.3, 15, 'd')]}
    got = asyncio.run(engine._prompt_token_ids(outputs, requested_ids, first_meta, 'prompt'))
    assert got == [11, 12, 13, 14, 15]


def test_prompt_token_ids_fallback_keeps_ids_when_not_expanded():
    engine = object.__new__(sglang_engine.SGLangEngine)
    outputs = [{'meta_info': {}}]
    requested_ids = [1, 2, 3]
    # Same length as requested -> no media expansion; keep the requested ids.
    first_meta = {'input_token_logprobs': [(None, 1, None), (-0.5, 2, 'a'), (-0.1, 3, 'b')]}
    got = asyncio.run(engine._prompt_token_ids(outputs, requested_ids, first_meta, 'prompt'))
    assert got == [1, 2, 3]
    # No input logprobs at all -> also keep the requested ids.
    got = asyncio.run(engine._prompt_token_ids(outputs, requested_ids, {}, 'prompt'))
    assert got == [1, 2, 3]


def test_prompt_token_ids_prefers_returned_ids_and_tokenizer():
    engine = object.__new__(sglang_engine.SGLangEngine)
    # New SGLang returns prompt_token_ids directly.
    got = asyncio.run(engine._prompt_token_ids([{'prompt_token_ids': [7, 8, 9]}], [1, 2], {}, 'prompt'))
    assert got == [7, 8, 9]
    # No requested ids and no returned ids -> tokenize the prompt.
    engine._tokenizer = SimpleNamespace(encode=lambda prompt, add_special_tokens: [9, 9])
    got = asyncio.run(engine._prompt_token_ids([{'meta_info': {}}], None, {}, 'prompt'))
    assert got == [9, 9]

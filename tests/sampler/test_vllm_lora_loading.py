import asyncio
from unittest.mock import MagicMock

import pytest

import torch

from twinkle.sampler.vllm_sampler.vllm_engine import VLLMEngine


def test_concurrent_lora_requests_share_one_load_task():
    async def run():
        engine = VLLMEngine.__new__(VLLMEngine)
        engine._lora_request_cache = {}
        engine._lora_load_tasks = {}
        request = object()
        load_count = 0

        async def load_lora(_path):
            nonlocal load_count
            load_count += 1
            await asyncio.sleep(.01)
            return request

        engine._load_lora = load_lora
        results = await asyncio.gather(*(engine._get_or_load_lora('/adapter') for _ in range(8)))

        assert load_count == 1
        assert results == [request] * 8
        assert engine._lora_request_cache == {'/adapter': request}
        assert engine._lora_load_tasks == {}

    asyncio.run(run())


def test_unload_lora_accepts_synchronous_engine_api():
    async def run():
        engine = VLLMEngine.__new__(VLLMEngine)
        request = MagicMock(lora_int_id=7)
        engine._lora_request_cache = {'/adapter': request}
        engine._lora_load_tasks = {}
        engine.engine = MagicMock()
        engine.engine.remove_lora.return_value = True

        await engine.unload_lora_paths(['/adapter'])

        engine.engine.remove_lora.assert_called_once_with(7)
        assert engine._lora_request_cache == {}

    asyncio.run(run())


def test_unload_lora_removes_a_just_completed_load():
    async def run():
        engine = VLLMEngine.__new__(VLLMEngine)
        request = MagicMock(lora_int_id=9)
        load_task = asyncio.create_task(asyncio.sleep(0, result=request))
        await load_task
        engine._lora_request_cache = {}
        engine._lora_load_tasks = {'/adapter': load_task}
        engine.engine = MagicMock()
        engine.engine.remove_lora.return_value = None

        await engine.unload_lora_paths(['/adapter'])

        engine.engine.remove_lora.assert_called_once_with(9)
        assert engine._lora_load_tasks == {}

    asyncio.run(run())


def test_packed_expert_lora_layouts_are_owned_by_mcore_bridge():
    pytest.importorskip('mcore_bridge')
    # The layout helpers moved to mcore-bridge; split gate/up halves fold into the packed
    # gate_up spelling there, and a lone down_proj adapter keeps its per-expert keys.
    from mcore_bridge.utils.moe_lora_layout import fuse_packed_expert_lora, has_packed_expert_lora

    def adapter(*projections):
        return {f'mlp.experts.0.{proj}.lora_{factor}.weight': torch.ones(2, 2)
                for proj in projections for factor in ('A', 'B')}

    assert has_packed_expert_lora(adapter('gate_up_proj', 'down_proj'))
    assert has_packed_expert_lora(adapter('gate_proj', 'up_proj', 'down_proj'))

    folded, did_fuse = fuse_packed_expert_lora(adapter('gate_proj', 'up_proj', 'down_proj'))
    assert did_fuse
    assert 'mlp.experts.base_layer.lora_A.weight' in folded
    assert not any('.experts.0.' in name for name in folded)

    lone, did_fuse = fuse_packed_expert_lora(adapter('down_proj'))
    assert not did_fuse
    assert set(lone) == set(adapter('down_proj'))


@pytest.mark.parametrize(
    ('peft_config', 'expected'),
    [
        # target_parameters (fused expert projections) stores one matrix per fused branch -> 3-D.
        ({'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']}, True),
        ({'moe_lora_fused': True}, True),
        ({'target_modules': ['q_proj', 'v_proj']}, False),
        # An empty target_parameters list is not a parameter-targeted mount.
        ({'target_modules': ['q_proj'], 'target_parameters': []}, False),
        ({}, False),
    ],
    ids=['target_parameters', 'moe_fused', 'plain_2d', 'empty_target_parameters', 'empty_config'])
def test_is_3d_lora_weight(peft_config, expected):
    from twinkle.patch.vllm_lora_weights import is_3d_lora_weight
    assert is_3d_lora_weight(peft_config) is expected

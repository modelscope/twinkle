# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import socket
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, TrainableTokensConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from twinkle.model.transformers.transformers import TransformersModel


def test_adapter_checkpoint_keeps_only_selected_persistent_buffers(tmp_path):
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    base = LlamaForCausalLM(config)
    base.head = nn.Linear(8, 2)
    base.head.register_buffer('temperature', torch.tensor([2.]))
    base.head.register_buffer('token_ids', torch.tensor([3, 4]))
    base.head.register_buffer('scratch', torch.tensor([99.]), persistent=False)
    base.register_buffer('backbone_buffer', torch.ones(128))
    model = get_peft_model(base, LoraConfig(r=2, target_modules=['q_proj'],
                           modules_to_save=['head']), adapter_name='decision')
    model.add_adapter('other', LoraConfig(r=2, target_modules=['q_proj'], modules_to_save=['head']))
    # Mirror the real strategy collector (AccelerateStrategy.get_adapter_state_dict): local
    # params + persistent buffers, filtered to saveable keys of THIS adapter. The unit under
    # test is the save-path normalization and the reload roundtrip, not a hand-picked param set.
    from twinkle.model.state_dict_utils import collect_local_state, is_saveable_adapter_key

    def _collect(m, adapter_name):
        state = collect_local_state(m, include_buffers=True)
        return {k: v.detach().cpu() for k, v in state.items()
                if is_saveable_adapter_key(k) and f'.{adapter_name}.' in k}

    strategy = SimpleNamespace(unwrap_model=lambda m: m, get_adapter_state_dict=_collect)
    wrapper = SimpleNamespace(strategy=strategy, model=model)
    saved = TransformersModel._get_adapter_state_dict_for_save(wrapper, 'decision')
    assert saved['base_model.model.head.temperature'].item() == 2
    assert saved['base_model.model.head.token_ids'].tolist() == [3, 4]
    assert not any('scratch' in k or 'backbone_buffer' in k or '.other.' in k for k in saved)
    from safetensors.torch import save_file, load_file
    save_file(saved, tmp_path / 'adapter.safetensors')
    saved = load_file(tmp_path / 'adapter.safetensors')
    model.base_model.model.head.modules_to_save['decision'].temperature.zero_()
    set_peft_model_state_dict(model, saved, adapter_name='decision')
    assert model.base_model.model.head.modules_to_save['decision'].temperature.item() == 2


# --------------------------------------------------------------------------------------------
# R1: trainable_tokens adapter checkpoints on ALL three strategies, against the PEFT oracle.
#
# trainable_tokens keeps its delta in a ParameterDict, so the runtime key ENDS with the
# adapter name (``...trainable_tokens_delta.default``). An infix-only ``'.default.' in key``
# test drops it and saves an EMPTY adapter while training itself looks healthy (the optimizer
# does get the parameter). The oracle is ``peft.get_peft_model_state_dict`` -- independent of
# twinkle's own key helpers.
# --------------------------------------------------------------------------------------------


def _tiny_llama():
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    return LlamaForCausalLM(config)


@pytest.fixture
def isolated_accelerator_state(monkeypatch):
    """Each backend builds a real strategy; accelerate's global state must not leak between them."""
    from accelerate.state import AcceleratorState
    env_before = dict(os.environ)
    AcceleratorState._reset_state(reset_partial_state=True)
    yield monkeypatch
    AcceleratorState._reset_state(reset_partial_state=True)
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    os.environ.clear()
    os.environ.update(env_before)


def _build_strategy(backend, monkeypatch):
    if backend == 'native_fsdp':
        from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
        return NativeFSDPStrategy(device_mesh=None, enable_ep=False)
    if backend == 'accelerate':
        from twinkle.model.transformers.strategy.accelerate import AccelerateStrategy
        return AccelerateStrategy(device_mesh=None, mixed_precision='no')
    assert backend == 'deepspeed'
    # Real DeepSpeedStrategy on CPU: single-rank gloo, no CUDA. If CUDA was already
    # initialized in this pytest process the CPU-only construction cannot be guaranteed,
    # so refuse loudly instead of silently grabbing a GPU.
    if torch.cuda.is_initialized():
        pytest.skip('CUDA already initialized in this pytest process; run this file in a CPU session')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('MASTER_ADDR', '127.0.0.1')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        monkeypatch.setenv('MASTER_PORT', str(sock.getsockname()[1]))
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setenv('WORLD_SIZE', '1')
    monkeypatch.setenv('LOCAL_RANK', '0')
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    return DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': 2},
        'train_micro_batch_size_per_gpu': 1,
        'gradient_accumulation_steps': 1,
    })


@pytest.mark.parametrize('backend', ['accelerate', 'deepspeed', 'native_fsdp'])
def test_trainable_tokens_adapter_save_matches_peft_oracle(backend, isolated_accelerator_state):
    strategy = _build_strategy(backend, isolated_accelerator_state)
    model = get_peft_model(_tiny_llama(),
                           TrainableTokensConfig(target_modules=['embed_tokens'], token_indices=[3, 4]),
                           adapter_name='default')
    oracle = get_peft_model_state_dict(model, adapter_name='default')
    assert oracle, 'oracle itself must be non-empty'

    raw = strategy.get_adapter_state_dict(model, 'default')
    assert raw, f'{backend}: strategy saved an EMPTY trainable_tokens adapter'
    assert any(k.endswith('.trainable_tokens_delta.default') for k in raw)

    wrapper = SimpleNamespace(strategy=strategy, model=model)
    saved = TransformersModel._get_adapter_state_dict_for_save(wrapper, 'default')
    assert set(saved) == set(oracle), f'{backend}: {sorted(set(oracle) - set(saved))} missing vs PEFT oracle'
    for key in oracle:
        assert torch.equal(saved[key], oracle[key])

    trainable = TransformersModel._get_trainable_parameters(wrapper, 'default')
    assert trainable, f'{backend}: optimizer would get zero trainable_tokens parameters'
    assert 'base_model.model.model.embed_tokens.trainable_tokens_delta.default' in trainable


def test_trainable_tokens_selection_is_scoped_to_the_requested_adapter():
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
    strategy = NativeFSDPStrategy(device_mesh=None, enable_ep=False)
    model = get_peft_model(_tiny_llama(),
                           TrainableTokensConfig(target_modules=['embed_tokens'], token_indices=[3, 4]),
                           adapter_name='default')
    model.add_adapter('other', TrainableTokensConfig(target_modules=['embed_tokens'], token_indices=[5, 6]))
    raw = strategy.get_adapter_state_dict(model, 'default')
    assert set(raw) == {'base_model.model.model.embed_tokens.trainable_tokens_delta.default'}

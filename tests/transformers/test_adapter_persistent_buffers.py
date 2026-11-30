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


@pytest.mark.parametrize('tie_word_embeddings', [False, True])
def test_ema_source_folds_trainable_tokens_into_the_bare_reference_key_space(tie_word_embeddings):
    """EMA source of a trainable_tokens policy: the bare model's key set, the delta rows replaced.

    The EMA reference is a bare model (``model.embed_tokens.weight``, no adapter tensors). The raw
    PEFT state spells it ``base_model.model.model.embed_tokens.base_layer.weight`` plus a
    ``trainable_tokens_delta`` the reference does not hold (the naive path KeyErrors), and the paired
    sender used to read ``module.lora_A`` off a TrainableTokensLayer, which has none (AttributeError).

    PLAN (case | input | expected | failure it kills):
    fold      | real PEFT trainable_tokens model, delta randomized away from the base rows |
    ``model.embed_tokens.weight`` == PEFT's own ``get_merged_weights``; the bare model's key set
    (tied lm_head duplicate dropped, untied lm_head kept) | the raw-state KeyError / the lora_A
    AttributeError; a merge that ADDS the delta instead of replacing the rows (PEFT's effective
    weight is an index_copy); a tied head double-send
 untouched | every other weight | bit-equal to the bare model | over-normalizing the non-adapter tensors
    """
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         tie_word_embeddings=tie_word_embeddings)
    base = LlamaForCausalLM(config)
    bare = {name: tensor.detach().clone() for name, tensor in base.state_dict().items()}
    model = get_peft_model(base, TrainableTokensConfig(target_modules=['embed_tokens'], token_indices=[3, 4]),
                           adapter_name='default')
    layer = model.base_model.model.model.embed_tokens
    with torch.no_grad():
        layer.trainable_tokens_delta['default'].normal_()  # away from the base rows init copies
    assert not torch.equal(layer.get_merged_weights(['default'])[3], bare['model.embed_tokens.weight'][3])

    shell = TransformersModel.__new__(TransformersModel)  # only the attributes the source reader uses
    # nn.Module.__setattr__ refuses submodule assignment (``shell.model = model`` below) until
    # Module.__init__ has run; __new__ alone leaves _modules/_parameters/_buffers unset.
    torch.nn.Module.__init__(shell)
    shell.strategy = SimpleNamespace(unwrap_model=lambda m: m)
    shell.model = model
    shell.hf_config = model.base_model.model.config
    state = dict(TransformersModel._get_local_ema_source_state(shell))

    # The tie flag is pinned per case: transformers 5.x defaults LlamaConfig.tie_word_embeddings
    # to False, so an untied lm_head.weight is a DISTINCT weight the reference must receive (the
    # old assertion dropped it, assuming the transformers 4.x tied default). When tied, PEFT wraps
    # the head in a tied TrainableTokensLayer spelled ``lm_head.base_layer.weight``; that is the
    # SAME shared storage as the embedding, so the source must DROP it (h09/P9: sending it blends
    # the reference's tied storage twice -- and once the deltas diverge, with two different values).
    expected_keys = set(bare) - ({'lm_head.weight'} if tie_word_embeddings else set())
    assert set(state) == expected_keys  # bare key set; the tied head duplicate dropped, untied kept
    assert not any('base_model.' in k or 'trainable_tokens' in k or 'token_indices' in k for k in state)
    torch.testing.assert_close(state['model.embed_tokens.weight'], layer.get_merged_weights(['default']))
    for name, tensor in state.items():
        if name == 'model.embed_tokens.weight':
            continue
        assert torch.equal(tensor, bare[name])
    # The raw state really is spelled the other way: the fix is what makes the blend findable.
    assert 'model.embed_tokens.weight' not in dict(model.state_dict())


def _ema_shell(model):
    shell = TransformersModel.__new__(TransformersModel)
    torch.nn.Module.__init__(shell)
    shell.strategy = SimpleNamespace(unwrap_model=lambda m: m)
    shell.model = model
    shell.hf_config = model.base_model.model.config
    return shell


def test_ema_source_trainable_tokens_fp32_delta_into_bf16_base():
    """h09/P3b: the real-flow dtype split -- fp32 trainable_tokens delta, bf16 base weight.

    ``index_copy`` is dtype-STRICT (unlike the LoRA branch's ``+``, which promotes), so a
    device-only ``delta.to(tensor.device)`` raises ``RuntimeError: index_copy_(): self and source
    expected to have the same dtype`` on the first real sync. The earlier CPU gate kept the delta
    bf16 and could never see this. The fold must cast the DELTA down to the base dtype -- exactly
    PEFT's own ``get_merged_weights`` (``delta.to(W)``) -- not upcast the base (wire dtype).
    """
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         tie_word_embeddings=False)
    base = LlamaForCausalLM(config).to(torch.bfloat16)
    model = get_peft_model(base, TrainableTokensConfig(target_modules=['embed_tokens'], token_indices=[3, 4]),
                           adapter_name='default')
    layer = model.base_model.model.model.embed_tokens
    with torch.no_grad():
        delta = layer.trainable_tokens_delta['default']
        # the real-flow split: fp32 master delta against a bf16 base weight
        delta.data = delta.data.float().normal_()
    assert layer.base_layer.weight.dtype == torch.bfloat16
    assert layer.trainable_tokens_delta['default'].dtype == torch.float32

    state = dict(TransformersModel._get_local_ema_source_state(_ema_shell(model)))
    merged = state['model.embed_tokens.weight']
    assert merged.dtype == torch.bfloat16, 'the merged key must keep the base wire dtype'
    # bit-exact against PEFT's own merge (which casts the delta with .to(W)); rtol=atol=0.
    torch.testing.assert_close(merged, layer.get_merged_weights(['default']), rtol=0, atol=0)
    # replacement, not addition: rows differ from the base, and from an additive fold
    base_rows = layer.base_layer.weight.detach()
    assert not torch.equal(merged[3], base_rows[3])
    additive = base_rows.clone()
    # delta row 0 corresponds to token_indices[0] == 3
    additive[3] = (base_rows[3].float() + layer.trainable_tokens_delta['default'][0]).to(torch.bfloat16)
    assert not torch.equal(merged[3], additive[3]), 'additive fold indistinguishable -- vacuous detector'


@pytest.mark.parametrize('tied', [True, False])
def test_ema_source_wrapped_lm_head_tied_dropped_untied_sent(tied):
    """h09/P9: the WRAPPED head spelling must not escape the tied-duplicate filter.

    PEFT spells the head ``lm_head.base_layer.weight``; a direct-parent ``[-2:-1] == ['lm_head']``
    check misses it. Tied: the head is the SAME storage as the embedding -- sending it blends the
    reference's tied storage TWICE (with diverged deltas, two different values); the source must
    carry the embedding only and the reference head mirrors it. Untied: the head is a legitimate
    independent weight and must still be sent, folded with its OWN delta. The deltas are forced
    apart here the way the real flow's fp32 master cast breaks PEFT's initial delta tie.
    The receiver op is the real ``CheckpointEngineMixin.blend_ema`` on a LIVE bare reference.
    """
    from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         tie_word_embeddings=tied)
    torch.manual_seed(11)
    base = LlamaForCausalLM(config)
    targets = ['embed_tokens'] if tied else ['embed_tokens', 'lm_head']
    model = get_peft_model(base, TrainableTokensConfig(target_modules=targets, token_indices=[3, 4]),
                           adapter_name='default')
    emb = model.base_model.model.model.embed_tokens
    head = model.base_model.model.lm_head
    assert hasattr(head, 'trainable_tokens_delta'), 'PEFT must wrap the head in both cases'
    with torch.no_grad():
        emb.trainable_tokens_delta['default'].normal_()
        # diverge the head delta from the embedding delta (breaks PEFT's tied-delta sharing)
        head.trainable_tokens_delta['default'].data = (
            emb.trainable_tokens_delta['default'].data.clone().add_(0.5))
    assert 'base_model.model.lm_head.base_layer.weight' in dict(model.state_dict())

    state = dict(TransformersModel._get_local_ema_source_state(_ema_shell(model)))
    torch.manual_seed(12)
    ref = LlamaForCausalLM(config)
    ref_state = dict(ref.state_dict())  # LIVE views: blending updates the model
    ref_before = {k: v.detach().clone() for k, v in ref_state.items()}
    expected_keys = set(ref_before) - ({'lm_head.weight'} if tied else set())
    assert set(state) == expected_keys, 'tied head must be dropped; untied head must be sent'
    with torch.no_grad():
        for name, tensor in state.items():
            CheckpointEngineMixin.blend_ema(ref_state[name], tensor, 0.6)
    emb_merged = emb.get_merged_weights(['default'])
    for name, after in ref_state.items():
        src = emb_merged if (tied and name == 'lm_head.weight') else state[name]
        expected = ref_before[name] * 0.6 + src * 0.4
        torch.testing.assert_close(after, expected, rtol=1e-6, atol=1e-7)
    if tied:
        # ONE blend of the shared storage; the head mirrors the embedding bit-for-bit
        assert torch.equal(ref_state['lm_head.weight'], ref_state['model.embed_tokens.weight'])
    else:
        # the untied head carries its OWN trained rows, not the embedding's
        torch.testing.assert_close(state['lm_head.weight'], head.get_merged_weights(['default']), rtol=0, atol=0)
        assert not torch.equal(state['lm_head.weight'], state['model.embed_tokens.weight'])


@pytest.mark.parametrize('tied', [True, False])
def test_ema_source_bare_policy_drops_the_tied_head_on_both_paths(tied):
    """A full-parameter policy has nothing to fold, yet a tied ``lm_head`` aliases the embedding:
    both EMA paths used to yield it and the reference's shared storage was blended twice.

    PLAN (case | input | expected | failure it kills):
    tied   | plain tied policy | neither source carries ``lm_head.weight`` | the double blend
    untied | plain untied policy | both sources carry it | over-filtering an independent head
    blend  | the manager's per-name blend on a live tied reference | embedding == a*ref + (1-a)*policy,
    exactly once | a second blend of the same storage (a^2 ref + ...)
    """
    from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         tie_word_embeddings=tied)
    torch.manual_seed(13)
    policy, reference = LlamaForCausalLM(config), LlamaForCausalLM(config)
    shell = TransformersModel.__new__(TransformersModel)
    torch.nn.Module.__init__(shell)
    shell.strategy = SimpleNamespace(unwrap_model=lambda m: m)
    shell.model = policy
    shell.hf_config = policy.config

    expected_keys = set(policy.state_dict()) - ({'lm_head.weight'} if tied else set())
    state = dict(TransformersModel._get_local_ema_source_state(shell))
    assert set(state) == expected_keys
    assert {name for name, _ in TransformersModel._get_local_weight_generator(shell)} == expected_keys

    ref_state = dict(reference.state_dict())  # LIVE views: blending updates the model
    ref_before = {k: v.detach().clone() for k, v in ref_state.items()}
    with torch.no_grad():
        for name, tensor in state.items():
            CheckpointEngineMixin.blend_ema(ref_state[name], tensor, 0.6)
    for name, after in ref_state.items():
        expected = ref_before[name] * 0.6 + policy.state_dict()[name] * 0.4
        torch.testing.assert_close(after, expected, rtol=1e-6, atol=1e-7)

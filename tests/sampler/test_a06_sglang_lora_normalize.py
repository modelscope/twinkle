# Copyright (c) ModelScope Contributors. All rights reserved.
"""A-06 sglang_lora: PEFT->sglang adapter normalization is faithful (no dropped/altered deltas).

Zero-card. Oracle: each output slice's trained delta B_slice @ A_slice must survive the re-layout
bit-for-bit, and the fused target vocabulary must match what sglang's LoRA buffers expect.
"""
import json
import os

import pytest
import torch
from safetensors.torch import save_file

from twinkle.sampler.sglang_sampler import sglang_lora

HAS_SGLANG = True
try:
    import sglang  # noqa: F401
except ImportError:
    HAS_SGLANG = False

MODEL_CONFIG = {
    'text_config': {
        'hidden_size': 64,
        'linear_key_head_dim': 8,
        'linear_num_key_heads': 2,
        'linear_value_head_dim': 8,
        'linear_num_value_heads': 4,
    }
}
KEY_DIM = 16
VALUE_DIM = 32
R = 4


def _make_adapter(tmp_path):
    """A tiny Qwen3.5-style adapter: GDN split (qkv/z/b/a) + attention q/k/v + gate/up."""
    torch.manual_seed(0)
    sd = {}
    p = 'base_model.model.model.layers.0.linear_attn.'
    sd[p + 'in_proj_qkv.lora_A.weight'] = torch.randn(R, 64)
    sd[p + 'in_proj_qkv.lora_B.weight'] = torch.randn(2 * KEY_DIM + VALUE_DIM, R)
    sd[p + 'in_proj_z.lora_A.weight'] = torch.randn(R, 64)
    sd[p + 'in_proj_z.lora_B.weight'] = torch.randn(VALUE_DIM, R)
    sd[p + 'in_proj_b.lora_A.weight'] = torch.randn(R, 64)
    sd[p + 'in_proj_b.lora_B.weight'] = torch.randn(4, R)
    sd[p + 'in_proj_a.lora_A.weight'] = torch.randn(R, 64)
    sd[p + 'in_proj_a.lora_B.weight'] = torch.randn(4, R)
    a = 'base_model.model.model.layers.1.self_attn.'
    for m, out in (('q_proj', 32), ('k_proj', 8), ('v_proj', 8)):
        sd[a + m + '.lora_A.weight'] = torch.randn(R, 64)
        sd[a + m + '.lora_B.weight'] = torch.randn(out, R)
    src = os.path.join(tmp_path, 'checkpoint-4')
    os.makedirs(src, exist_ok=True)
    save_file(sd, os.path.join(src, 'adapter_model.safetensors'))
    cfg = {'r': R, 'lora_alpha': 16, 'target_modules': r'^(model\.language_model(?=\.).*\.(q_proj|in_proj_a))$'}
    with open(os.path.join(src, 'adapter_config.json'), 'w') as f:
        json.dump(cfg, f)
    return src, sd


def test_normalize_target_modules_folds_gdn_and_attention():
    fused = sglang_lora.normalize_target_modules(
        ['q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a',
         'o_proj', 'out_proj', 'down_proj'])
    assert fused == sorted(['qkv_proj', 'gate_up_proj', 'in_proj_qkvz', 'in_proj_ba', 'o_proj', 'out_proj', 'down_proj'])


def test_needs_normalization_regex_and_gdn():
    assert sglang_lora.needs_normalization({'target_modules': '^regex$'}, [])
    assert sglang_lora.needs_normalization({'target_modules': ['q_proj']}, ['x.in_proj_qkv.lora_A.weight'])
    assert not sglang_lora.needs_normalization({'target_modules': ['q_proj']}, ['x.q_proj.lora_A.weight'])
    assert not sglang_lora.needs_normalization({'target_modules': 'all-linear'}, ['x.q_proj.lora_A.weight'])


def test_transform_preserves_every_delta(tmp_path):
    src, sd = _make_adapter(tmp_path)
    new = sglang_lora.transform_state_dict(sd, MODEL_CONFIG)
    p = 'base_model.model.model.layers.0.linear_attn.'
    # qkv split: shared A across q/k/v, B row-split; each slice delta equals the original rows.
    b_qkv = sd[p + 'in_proj_qkv.lora_B.weight']
    a_qkv = sd[p + 'in_proj_qkv.lora_A.weight']
    for sub, lo, hi in (('q', 0, KEY_DIM), ('k', KEY_DIM, 2 * KEY_DIM), ('v', 2 * KEY_DIM, 2 * KEY_DIM + VALUE_DIM)):
        assert torch.equal(new[p + f'in_proj_{sub}.lora_A.weight'], a_qkv)
        delta_new = new[p + f'in_proj_{sub}.lora_B.weight'] @ new[p + f'in_proj_{sub}.lora_A.weight']
        assert torch.equal(delta_new, b_qkv[lo:hi] @ a_qkv)
    # z untouched
    assert torch.equal(new[p + 'in_proj_z.lora_B.weight'], sd[p + 'in_proj_z.lora_B.weight'])
    # ba pre-stacked: A along rank, B along output; slice deltas preserved
    a_ba = new[p + 'in_proj_ba.lora_A.weight']
    b_ba = new[p + 'in_proj_ba.lora_B.weight']
    assert a_ba.shape == (2 * R, 64) and b_ba.shape == (8, R)
    assert torch.equal(b_ba[:4] @ a_ba[:R], sd[p + 'in_proj_b.lora_B.weight'] @ sd[p + 'in_proj_b.lora_A.weight'])
    assert torch.equal(b_ba[4:] @ a_ba[R:], sd[p + 'in_proj_a.lora_B.weight'] @ sd[p + 'in_proj_a.lora_A.weight'])
    # original split keys are gone (sglang would not stack them)
    assert p + 'in_proj_qkv.lora_A.weight' not in new
    assert p + 'in_proj_b.lora_A.weight' not in new


def test_materialize_does_not_touch_source(tmp_path):
    src, sd = _make_adapter(tmp_path)
    before = open(os.path.join(src, 'adapter_config.json')).read()
    cache = os.path.join(tmp_path, 'cache')
    dst = sglang_lora.materialize_normalized_adapter(src, MODEL_CONFIG, cache)
    assert dst != src and os.path.dirname(dst) == cache
    assert open(os.path.join(src, 'adapter_config.json')).read() == before
    cfg = json.load(open(os.path.join(dst, 'adapter_config.json')))
    assert isinstance(cfg['target_modules'], list) and 'in_proj_ba' in cfg['target_modules']
    # idempotent reuse
    assert sglang_lora.materialize_normalized_adapter(src, MODEL_CONFIG, cache) == dst


@pytest.mark.skipif(not HAS_SGLANG, reason='sglang not installed')
def test_external_model_package_teaches_in_proj_ba():
    os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] = 'twinkle.sampler.sglang_sampler.sglang_ext_models'
    try:
        from sglang.srt.models.registry import ModelRegistry
        # registered under the STOCK arch name; fast-path returns the Twinkle subclass
        cls, _ = ModelRegistry.resolve_model_cls(['Qwen3_5ForConditionalGeneration'])
        assert cls.get_stacked_multiply(None, 'in_proj_ba') == 2
        assert cls.get_stacked_multiply(None, 'qkv_proj') == 3
        assert cls.__module__.endswith('sglang_ext_models.qwen3_5_lora')
        from sglang.srt.lora import mem_pool
        assert 'in_proj_ba' in mem_pool.ATTN_TP_LORA_MODULE_NAMES
    finally:
        os.environ.pop('SGLANG_EXTERNAL_MODEL_PACKAGE', None)


# --- REVIEW-FIX-1206 U3 (item 4): non-GDN adapters must not read GDN dims -------------------------
# Pre-fix, transform_state_dict read cfg['linear_key_head_dim'] at ENTRY, so any non-Qwen3.5
# adapter (regex target_modules included) raised KeyError on a config with no linear_* keys.


def _non_gdn_state_dict():
    """A regular (non-GDN) LoRA adapter: attention + MLP factors only, no in_proj_* keys."""
    torch.manual_seed(0)
    sd = {}
    a = 'base_model.model.model.layers.0.self_attn.'
    for m, out in (('q_proj', 32), ('k_proj', 8), ('v_proj', 8), ('o_proj', 64)):
        sd[a + m + '.lora_A.weight'] = torch.randn(R, 64)
        sd[a + m + '.lora_B.weight'] = torch.randn(out, R)
    mlp = 'base_model.model.model.layers.0.mlp.'
    for m, out in (('gate_proj', 128), ('up_proj', 128), ('down_proj', 64)):
        sd[mlp + m + '.lora_A.weight'] = torch.randn(R, 64)
        sd[mlp + m + '.lora_B.weight'] = torch.randn(out, R)
    return sd


@pytest.mark.parametrize('model_config', [{}, {'hidden_size': 64}, {'text_config': {'hidden_size': 64}}])
def test_transform_non_gdn_without_linear_keys_passes_through(model_config):
    sd = _non_gdn_state_dict()
    new = sglang_lora.transform_state_dict(sd, model_config)  # pre-fix: KeyError linear_key_head_dim
    assert set(new) == set(sd)
    for key in sd:
        assert new[key] is sd[key]  # untouched pass-through, not even a copy


def test_transform_non_gdn_keeps_non_lora_keys():
    sd = _non_gdn_state_dict()
    sd['base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight'] = torch.randn(32, 64)
    new = sglang_lora.transform_state_dict(sd, {'hidden_size': 64})
    assert set(new) == set(sd)
    assert new['base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight'] is sd[
        'base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight']


def test_materialize_non_gdn_regex_adapter_without_linear_keys(tmp_path):
    # The real registration path (item 4's KeyError site): a regex-target adapter on a non-GDN
    # base model whose config.json carries no linear_* dims must materialize without raising.
    sd = _non_gdn_state_dict()
    src = os.path.join(tmp_path, 'checkpoint-4')
    os.makedirs(src, exist_ok=True)
    save_file(sd, os.path.join(src, 'adapter_model.safetensors'))
    cfg = {'r': R, 'lora_alpha': 16, 'target_modules': r'.*\.(q_proj|k_proj|v_proj|o_proj)$'}
    with open(os.path.join(src, 'adapter_config.json'), 'w') as f:
        json.dump(cfg, f)
    dst = sglang_lora.materialize_normalized_adapter(src, {'hidden_size': 64}, os.path.join(tmp_path, 'cache'))
    assert dst != src
    new_cfg = json.load(open(os.path.join(dst, 'adapter_config.json')))
    assert isinstance(new_cfg['target_modules'], list) and 'qkv_proj' in new_cfg['target_modules']
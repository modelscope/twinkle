# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import json
import pytest
import torch

from twinkle.model.transformers.weight_converters import ExpertAdapterLayout, create_weight_converter

pytest.importorskip('transformers.models.deepseek_v4')


def _converter(model_dir=None):
    return create_weight_converter(SimpleNamespace(model_type='deepseek_v4'), model_dir)


def _tiny_config(experts=4):
    from transformers import DeepseekV4Config

    return DeepseekV4Config(
        vocab_size=32, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, head_dim=16, q_lora_rank=16, n_routed_experts=experts, num_experts_per_tok=1,
        o_groups=2, o_lora_rank=8, index_n_heads=2, index_head_dim=16, index_topk=2,
        partial_rotary_factor=0.5, max_position_embeddings=128, use_cache=False,
        compress_rates={'heavily_compressed_attention': 8, 'compressed_sparse_attention': 4},
        layer_types=['heavily_compressed_attention', 'compressed_sparse_attention'])


ATTENTION_TARGETS = r'model\.layers\.\d+\.self_attn\.(q_a_proj|q_b_proj|kv_proj|o_b_proj)'
EXPERT_TARGETS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']


def _tiny_lora_actor(rank=3, experts=4, target_modules=ATTENTION_TARGETS):
    from peft import LoraConfig, get_peft_model
    from transformers import DeepseekV4ForCausalLM

    torch.manual_seed(0)
    model = DeepseekV4ForCausalLM._from_config(_tiny_config(experts), dtype=torch.float32,
                                               attn_implementation='eager')
    config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=target_modules,
                        target_parameters=EXPERT_TARGETS)
    peft_model = get_peft_model(model, config)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if 'lora_' in name:
                parameter.normal_()
    return peft_model, config


def _adapter_file_state(peft_model):
    """The adapter as PEFT saves it, without the ``base_model.model.`` prefix."""
    from peft.utils import get_peft_model_state_dict

    return {name.removeprefix('base_model.model.'): tensor
            for name, tensor in get_peft_model_state_dict(peft_model).items()}


def _expert_layouts(peft_model):
    return {
        name.removeprefix('base_model.model.'): ExpertAdapterLayout(
            module.parameter_name, module.num_experts, module._did_swap_in_out_features)
        for name, module in peft_model.named_modules() if hasattr(module, 'parameter_name')
    }


@pytest.mark.parametrize(('model_type', 'quantization', 'expert_dtype'), [
    ('llama', None, None),
    ('deepseek_v4', {'quant_method': 'fp8'}, None),
    ('deepseek_v4', None, 'fp4'),
    ('deepseek_v4', None, 'fp8'),
])
def test_unmatched_export_uses_default_layout(model_type, quantization, expert_dtype):
    config = SimpleNamespace(model_type=model_type, quantization_config=quantization, expert_dtype=expert_dtype)
    assert create_weight_converter(config, None) is None


def test_actor_syncs_rollout_layout_and_saves_peft_checkpoint(tmp_path):
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
    from twinkle.model.transformers.transformers import TransformersModel

    model, config = _tiny_lora_actor()
    actor = object.__new__(TransformersModel)
    torch.nn.Module.__init__(actor)
    actor._model_prepared = False
    actor.model = model
    actor.model_id = None
    actor.hf_config = model.config
    actor.strategy = NativeFSDPStrategy(enable_ep=False)
    actor.optimizer_group = {'default': SimpleNamespace(adapter_config=config, cur_step=1, template=None)}
    actor._default_tokenizer = SimpleNamespace(save_pretrained=lambda _: None)

    base = dict(actor._get_weight_generator())
    assert 'layers.0.attn.wq_a.weight' in base
    assert 'layers.0.ffn.experts.3.w1.weight' in base
    assert all('lora_' not in name for name in base)

    peft_config = actor.get_peft_config_dict()
    adapter = dict(actor._get_weight_generator(base_sync_done=True))
    assert 'model.layers.0.self_attn.wq_a.lora_A.weight' in adapter
    assert 'model.layers.0.mlp.experts.base_layer.lora_B.weight' in adapter
    assert all('lora_' in name for name in adapter)
    assert peft_config['twinkle_fused_expert_lora'] is True
    assert 'wq_a' in peft_config['target_modules']
    assert config.target_modules == ATTENTION_TARGETS

    actor.save('step1', output_dir=str(tmp_path))
    checkpoint = tmp_path / 'step1'
    assert (checkpoint / 'adapter_model.safetensors').is_file()
    assert json.loads((checkpoint / 'adapter_config.json').read_text())['target_modules'] == ATTENTION_TARGETS


def test_base_weights_use_release_checkpoint_names():
    layer = 'model.layers.3.'
    gate_up = torch.arange(48).view(2, 6, 4).bfloat16()
    down = torch.arange(24).view(2, 4, 3).bfloat16()
    other = torch.arange(3, dtype=torch.float32)
    names = {
        'model.hc_head.hc_fn': 'hc_head_fn',
        layer + 'attn_hc.scale': 'layers.3.hc_attn_scale',
        layer + 'self_attn.kv_norm.weight': 'layers.3.attn.kv_norm.weight',
        layer + 'self_attn.sinks': 'layers.3.attn.attn_sink',
        layer + 'self_attn.compressor.kv_norm.weight': 'layers.3.attn.compressor.norm.weight',
        layer + 'self_attn.compressor.indexer.kv_proj.weight': 'layers.3.attn.indexer.compressor.wkv.weight',
        layer + 'self_attn.compressor.indexer.gate_proj.weight': 'layers.3.attn.indexer.compressor.wgate.weight',
        layer + 'self_attn.compressor.indexer.kv_norm.weight': 'layers.3.attn.indexer.compressor.norm.weight',
        layer + 'self_attn.compressor.indexer.position_bias': 'layers.3.attn.indexer.compressor.ape',
        layer + 'self_attn.compressor.indexer.q_b_proj.weight': 'layers.3.attn.indexer.wq_b.weight',
        layer + 'self_attn.compressor.indexer.scorer.weights_proj.weight': 'layers.3.attn.indexer.weights_proj.weight',
    }
    weights = {key: other for key in names}
    weights.update({layer + 'mlp.experts.gate_up_proj': gate_up, layer + 'mlp.experts.down_proj': down})
    exported = dict(_converter().convert_base(weights.items()))
    for key in names.values():
        torch.testing.assert_close(exported.pop(key), other)
    for expert in range(2):
        prefix = f'layers.3.ffn.experts.{expert}.'
        torch.testing.assert_close(exported.pop(prefix + 'w1.weight'), gate_up[expert, :3])
        torch.testing.assert_close(exported.pop(prefix + 'w3.weight'), gate_up[expert, 3:])
        torch.testing.assert_close(exported.pop(prefix + 'w2.weight'), down[expert])
    assert not exported


@pytest.mark.parametrize('sharded', [True, False])
def test_base_weights_restore_origin_names_as_expert_views(tmp_path, sharded):
    from safetensors.torch import save_file

    gate_up = torch.arange(24).reshape(2, 4, 3).bfloat16()
    norm = torch.ones(3)
    original = {
        'model.layers.0.attn.kv_norm.weight': norm,
        'layers.0.attn.indexer.compressor.norm.weight': norm.clone(),
    }
    for expert in range(2):
        for projection, part in zip(('gate_proj', 'up_proj'), gate_up[expert].chunk(2), strict=True):
            original[f'model.layers.0.ffn.experts.{expert}.{projection}.weight'] = part.clone()
    if sharded:
        # The converter only needs the index; no shard payload is present here.
        index = {'weight_map': dict.fromkeys(original, 'model-00001-of-00001.safetensors')}
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    else:
        save_file(original, str(tmp_path / 'model.safetensors'))
    runtime = {
        'model.layers.0.self_attn.kv_norm.weight': norm,
        'model.layers.0.self_attn.compressor.indexer.kv_norm.weight': norm,
        'model.layers.0.mlp.experts.gate_up_proj': gate_up,
    }
    result = dict(_converter(tmp_path).convert_base(runtime.items()))
    assert result.keys() == original.keys()
    for key, tensor in result.items():
        torch.testing.assert_close(tensor, original[key])
        if '.experts.' in key:
            assert tensor.untyped_storage().data_ptr() == gate_up.untyped_storage().data_ptr()


def test_base_expert_shards_are_numbered_globally():
    down = torch.arange(48.).view(4, 4, 3)

    def shards(tensor):
        assert tensor is down
        yield 0, down[:2]
        yield 2, down[2:]

    exported = dict(_converter().convert_base([('model.layers.0.mlp.experts.down_proj', down)],
                                              expert_shards=shards))
    assert list(exported) == [f'layers.0.ffn.experts.{expert}.w2.weight' for expert in range(4)]
    for expert in range(4):
        torch.testing.assert_close(exported[f'layers.0.ffn.experts.{expert}.w2.weight'], down[expert])


def test_base_names_follow_the_receiver_lora_wrappers():
    weight = torch.ones(2, 2)
    runtime = [
        ('model.layers.0.self_attn.q_a_proj.weight', weight),
        ('model.layers.0.self_attn.o_a_proj.weight', weight),
        ('model.layers.0.mlp.experts.down_proj', torch.ones(1, 2, 2)),
        ('lm_head.weight', weight),
    ]
    receiver_keys = [
        'model.layers.0.self_attn.wq_a.base_layer.weight',  # wrapped by a LoRA layer
        'model.layers.0.self_attn.wo_a.weight',
        'model.layers.0.mlp.experts.base_layer.w2_weight',
        'lm_head.weight',
    ]
    converter = _converter()
    assert [name for name, _ in converter.convert_base(runtime, receiver_keys=receiver_keys)] == [
        'layers.0.attn.wq_a.base_layer.weight',
        'layers.0.attn.wo_a.weight',
        'layers.0.ffn.experts.0.w2.weight',
        'head.weight',
    ]
    # A receiver that did not report its keys gets plain checkpoint names.
    assert [name for name, _ in converter.convert_base(runtime)][0] == 'layers.0.attn.wq_a.weight'


def test_attention_adapter_is_renamed_to_receiver_modules():
    peft_model, _ = _tiny_lora_actor()
    state = {name: tensor for name, tensor in _adapter_file_state(peft_model).items() if '.self_attn.' in name}
    receiver_keys = [f'model.layers.{layer}.self_attn.{module}.base_layer.weight'
                     for layer in range(2) for module in ('wq_a', 'wq_b', 'wkv', 'wo_b')]
    converted = dict(_converter().convert_adapter(state.items(), receiver_keys=receiver_keys))
    assert len(converted) == len(state) == 16
    renames = {'q_a_proj': 'wq_a', 'q_b_proj': 'wq_b', 'kv_proj': 'wkv', 'o_b_proj': 'wo_b'}
    for name, tensor in state.items():
        head, module, side, leaf = name.rsplit('.', 3)
        assert converted[f'{head}.{renames[module]}.{side}.{leaf}'] is tensor
    # The adapter file prefix is accepted too, so a saved adapter converts unchanged.
    prefixed = {f'base_model.model.{name}': tensor for name, tensor in state.items()}
    assert dict(_converter().convert_adapter(prefixed.items())).keys() == converted.keys()


@pytest.mark.parametrize('name', [
    'model.layers.0.self_attn.o_a_proj.lora_A.weight',
    'model.layers.0.self_attn.compressor.kv_proj.lora_A.weight',
    'model.layers.0.self_attn.compressor.indexer.q_b_proj.lora_B.weight',
    'model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight',
    'model.layers.0.mlp.gate.lora_A.weight',
    'model.mtp.0.self_attn.q_a_proj.lora_A.weight',
    'model.layers.0.self_attn.q_a_proj.weight',
])
def test_adapter_targets_the_receiver_ignores_are_refused(name):
    with pytest.raises(ValueError, match='vLLM-Ascend'):
        list(_converter().convert_adapter([(name, torch.zeros(1, 1))]))


def test_adapter_target_missing_on_the_receiver_is_refused():
    weights = [('model.layers.0.self_attn.q_a_proj.lora_A.weight', torch.zeros(1, 1))]
    with pytest.raises(ValueError, match='receiver has no module model.layers.0.self_attn.wq_a'):
        list(_converter().convert_adapter(weights, receiver_keys=['model.layers.0.self_attn.wkv.weight']))


def _vllm_expert_delta(lora_a, lora_b, experts, scaling):
    """Per-expert delta the way vLLM slices a fused expert LoRA (``_convert_3d_to_2d_moe_lora``)."""
    a = lora_a.reshape(experts, -1, lora_a.shape[-1])
    b = lora_b.reshape(lora_b.shape[0], -1, experts).permute(2, 0, 1)
    return torch.bmm(b, a) * scaling


@pytest.mark.parametrize('rank', [1, 3])
def test_expert_adapter_matches_peft_delta_in_the_fused_layout(rank):
    experts = 4
    peft_model, _ = _tiny_lora_actor(rank=rank, experts=experts)
    state = _adapter_file_state(peft_model)
    converted = dict(_converter().convert_adapter(state.items(), expert_adapters=_expert_layouts(peft_model)))
    assert len(converted) == len(state)
    hidden, intermediate = 32, 16
    for layer in range(2):
        wrapper = peft_model.base_model.model.model.layers[layer].mlp.experts
        prefix = f'model.layers.{layer}.mlp.experts'
        by_parameter = {wrapper.parameter_name: wrapper, wrapper.base_layer.parameter_name: wrapper.base_layer}
        shapes = {'gate_up_proj': (hidden, 2 * intermediate), 'down_proj': (intermediate, hidden)}
        for parameter, module in (('gate_up_proj', f'{prefix}.base_layer'), ('down_proj', prefix)):
            lora_a, lora_b = converted[f'{module}.lora_A.weight'], converted[f'{module}.lora_B.weight']
            in_features, out_features = shapes[parameter]
            assert lora_a.shape == (rank * experts, in_features)
            assert lora_b.shape == (out_features, rank * experts)
            source = by_parameter[parameter]
            expected = source.get_delta_weight('default')
            # The HF parameter is [E, out, in]; PEFT's delta is added to it without a transpose.
            assert expected.shape == getattr(source.get_base_layer(), parameter).shape
            torch.testing.assert_close(
                _vllm_expert_delta(lora_a, lora_b, experts, source.scaling['default']), expected, atol=1e-5, rtol=1e-5)


def test_expert_adapter_passes_through_when_peft_already_swapped():
    rank, experts = 2, 3
    lora_a, lora_b = torch.randn(rank * experts, 5), torch.randn(7, rank * experts)
    layouts = {'model.layers.0.mlp.experts': ExpertAdapterLayout('down_proj', experts, True)}
    converted = dict(_converter().convert_adapter(
        [('model.layers.0.mlp.experts.lora_A.weight', lora_a), ('model.layers.0.mlp.experts.lora_B.weight', lora_b)],
        expert_adapters=layouts))
    assert converted['model.layers.0.mlp.experts.lora_A.weight'] is lora_a
    assert converted['model.layers.0.mlp.experts.lora_B.weight'] is lora_b


def test_expert_adapter_needs_its_wrapper_layout_and_both_sides():
    lora_a, lora_b = torch.zeros(4, 8), torch.zeros(8, 4)
    name = 'model.layers.0.mlp.experts.base_layer'
    with pytest.raises(ValueError, match='orientation cannot be read from tensor shapes'):
        list(_converter().convert_adapter([(f'{name}.lora_A.weight', lora_a), (f'{name}.lora_B.weight', lora_b)]))
    layouts = {name: ExpertAdapterLayout('gate_up_proj', 2, False)}
    with pytest.raises(ValueError, match='without both lora_A and lora_B'):
        list(_converter().convert_adapter([(f'{name}.lora_A.weight', lora_a)], expert_adapters=layouts))
    with pytest.raises(ValueError, match='Unexpected expert adapter shapes'):
        list(_converter().convert_adapter(
            [(f'{name}.lora_A.weight', lora_a), (f'{name}.lora_B.weight', lora_b)],
            expert_adapters={name: ExpertAdapterLayout('gate_up_proj', 3, False)}))


def test_adapter_config_names_the_receiver_modules():
    _, config = _tiny_lora_actor()
    converter = _converter()
    source = config.to_dict()
    converted = converter.convert_adapter_config(source)
    assert converted['target_modules'] == r'model\.layers\.\d+\.self_attn\.(wq_a|wq_b|wkv|wo_b)'
    assert converted['target_parameters'] == EXPERT_TARGETS
    assert converted['r'] == source['r'] and converted['lora_alpha'] == source['lora_alpha']
    assert source['target_modules'] == ATTENTION_TARGETS
    listed = converter.convert_adapter_config({'target_modules': ['q_a_proj', 'self_attn.kv_proj', 'experts']})
    assert listed['target_modules'] == ['experts', 'self_attn.wkv', 'wq_a']

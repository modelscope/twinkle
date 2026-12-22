import os
import pytest
import sys
import torch
import types
from pathlib import Path


def _ensure_dummy_zmq():
    if "zmq" in sys.modules:
        return
    sys.modules["zmq"] = types.SimpleNamespace(
        Context=object,
        Socket=object,
        RCVTIMEO=1,
        SNDTIMEO=2,
        LINGER=3,
    )


def test_ep_target_parameter_lora_gather_dim_matches_peft_flattening():
    _ensure_dummy_zmq()
    from twinkle.model.transformers.strategy.native_fsdp import _ep_expert_state_dict_gather_dim

    assert _ep_expert_state_dict_gather_dim("model.layers.0.mlp.experts.lora_A.weight") == 0
    assert _ep_expert_state_dict_gather_dim("model.layers.0.mlp.experts.base_layer.lora_A.weight") == 0
    assert _ep_expert_state_dict_gather_dim("model.layers.0.mlp.experts.lora_B.weight") == 1
    assert _ep_expert_state_dict_gather_dim("model.layers.0.mlp.experts.base_layer.lora_B.weight") == 1
    assert _ep_expert_state_dict_gather_dim("model.layers.0.mlp.experts._twinkle_lora_gate_up_proj.lora_B.lora_0.weight") == 0


@pytest.fixture
def dsv4_checkpoint(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    config_cls = pytest.importorskip('transformers.models.deepseek_v4.configuration_deepseek_v4').DeepseekV4Config
    config = config_cls(vocab_size=32, hidden_size=64, moe_intermediate_size=32, num_hidden_layers=1,
                        num_attention_heads=2, head_dim=32, q_lora_rank=32, o_lora_rank=32, o_groups=1,
                        n_routed_experts=4, num_experts_per_tok=2, num_nextn_predict_layers=0,
                        partial_rotary_factor=.5, layer_types=['sliding_attention'])
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        model.model.layers[0].mlp.gate.tid2eid.copy_(torch.arange(64).reshape(32, 2) % 4)
    model.save_pretrained(tmp_path)
    tokenizer = Tokenizer(WordLevel({f'w{i}': i for i in range(32)}, unk_token='w0'))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='w0', pad_token='w0').save_pretrained(tmp_path)
    return tmp_path


def _train_and_save_tenants(directory, mesh):
    from peft import LoraConfig
    from safetensors.torch import load_file
    from twinkle import initialize
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    initialize(mode='local', global_device_mesh=mesh)
    targets = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
    distributed = mesh.world_size > 1
    model = MultiLoraTransformersModel(
        model_id=str(directory), device_mesh=mesh, strategy='native_fsdp', memory_efficient_init=distributed,
        fsdp_config={'expert_parallel': {'enabled': True}} if distributed else {},
        mixed_precision='bf16' if distributed else 'no', dtype=torch.bfloat16 if distributed else torch.float32,
        gradient_checkpointing=False, max_loras=2, max_r=4, target_modules=['q_a_proj'], target_parameters=targets)
    config = LoraConfig(r=4, lora_alpha=8, target_modules=['q_a_proj'], target_parameters=targets)
    tenants = {'tenant_a': [1, 2, 3, 4], 'tenant_b': [4, 3, 2, 1]}

    def register(name):
        model.add_adapter_to_model(name, config)
        model.set_processor('InputProcessor', padding_side='right', adapter_name=name)
        model.set_loss('CrossEntropyLoss', adapter_name=name)
        model.set_optimizer('AdamW', lr=.001, adapter_name=name)

    def backward(name, labels):
        model.forward_backward(inputs=[{'input_ids': [0, 1, 2, 3], 'labels': labels}], adapter_name=name)

    for name in tenants:
        register(name)
    trained = {}
    for name, labels in tenants.items():
        backward(name, labels)
        model.clip_grad_and_step(adapter_name=name)
        trained[name] = {k: v.detach().cpu().clone() for k, v in model.get_state_dict(adapter_name=name).items()}

    saved = {}
    for name in tenants:
        path = model.save(name, output_dir=str(directory / 'adapters'), adapter_name=name,
                          save_optimizer=name == 'tenant_a')
        saved[name] = load_file(Path(path) / 'adapter_model.safetensors')
        # Training the other tenant must leave this tenant's completed update intact.
        torch.testing.assert_close(saved[name], trained[name], rtol=0, atol=0)
        experts = [v for k, v in saved[name].items() if '.experts.' in k]
        assert len(experts) == 4
        assert all(v.size(0) == 4 and torch.isfinite(v).all() and v.count_nonzero() for v in experts)
    assert any(not torch.equal(value, saved['tenant_b'][key]) for key, value in saved['tenant_a'].items()
               if '.experts.' in key and '.lora_B.' in key)

    # B disconnects after backward. The same first update on its reused slot must reproduce the clean run.
    backward('tenant_b', tenants['tenant_a'])
    model.remove_adapter('tenant_b')
    register('replacement')
    backward('replacement', tenants['tenant_b'])
    model.clip_grad_and_step(adapter_name='replacement')
    actual = {k: v.detach().cpu() for k, v in model.get_state_dict(adapter_name='replacement').items()}
    torch.testing.assert_close(actual, saved['tenant_b'])

    # The replacement occupies B's slot. Resume A there and compare the next update.
    model.load('tenant_a', output_dir=str(directory / 'adapters'), adapter_name='replacement', load_optimizer=True)
    for name in ('tenant_a', 'replacement'):
        backward(name, tenants['tenant_a'])
        model.clip_grad_and_step(adapter_name=name)
    torch.testing.assert_close(model.get_state_dict(adapter_name='replacement'),
                               model.get_state_dict(adapter_name='tenant_a'))


def test_dsv4_multi_lora_saves_separate_tenant_weights(dsv4_checkpoint, monkeypatch):
    from twinkle import DeviceMesh, Platform

    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    _train_and_save_tenants(dsv4_checkpoint, DeviceMesh.from_sizes(device_type='cpu', dp_size=1))


def _train_npu_worker(rank, directory, port):
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from twinkle import DeviceMesh
    from twinkle.utils import ensure_hccl_socket_env

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE='4', WORLD_SIZE='4',
                      MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    ensure_hccl_socket_env(port)
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    try:
        mesh = DeviceMesh.from_sizes(device_type='npu', world_size=4, fsdp_size=4, ep_size=2, ep_fsdp_size=2)
        _train_and_save_tenants(directory, mesh)
    finally:
        dist.destroy_process_group()


@pytest.mark.accel(4, backend='hccl')
def test_dsv4_ep_fsdp_saves_separate_tenant_weights_on_npu(dsv4_checkpoint):
    from twinkle.utils import find_free_port

    torch.multiprocessing.spawn(_train_npu_worker, args=(dsv4_checkpoint, find_free_port('127.0.0.1')), nprocs=4)

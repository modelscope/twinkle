# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


def _make_checkpoint(directory, ep_size):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    if ep_size > 1:
        transformers = pytest.importorskip('transformers')
        if not hasattr(transformers, 'Qwen3_5MoeConfig'):
            pytest.skip('Qwen3.5 MoE requires a Transformers version with Qwen3_5MoeConfig')
        config = transformers.Qwen3_5MoeConfig(
            text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                             moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
                             layer_types=['full_attention']),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                               out_hidden_size=16, patch_size=2, temporal_patch_size=2,
                               spatial_merge_size=2))
        model = transformers.Qwen3_5MoeForConditionalGeneration(config)
    else:
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
        model = Qwen2ForCausalLM(config)
    model.save_pretrained(directory)
    tokenizer = Tokenizer(WordLevel({f'w{i}': i for i in range(32)}, unk_token='w0'))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='w0', pad_token='w0').save_pretrained(directory)


def _save_initial_snapshot(rank, directory, ep_size, export_first=False):
    import torch.distributed as dist
    from peft import LoraConfig
    from safetensors.torch import load_file

    from twinkle import DeviceGroup, DeviceMesh, Platform, initialize
    from twinkle.model.state_dict_utils import is_lora_state_key, is_saveable_adapter_key, normalize_adapter_keys
    from twinkle.model.transformers import TransformersModel
    from twinkle.model.transformers.strategy import native_fsdp
    from twinkle.model.transformers.strategy.native_fsdp import (
        _detect_ep_expert_names,
        _ep_expert_state_dict_gather_dim,
        _resolve_full_state_source_key,
    )
    from twinkle.utils.framework import Torch

    world_size = 4 if ep_size > 1 else 2
    os.environ.update(RANK=str(rank), LOCAL_RANK='0', WORLD_SIZE=str(world_size))
    os.environ.pop('LOCAL_WORLD_SIZE', None)
    dist.init_process_group('gloo', init_method=f'file://{directory}/pg', rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=20))
    try:
        mesh = DeviceMesh.from_sizes(world_size=world_size, fsdp_size=world_size, device_type='cpu',
                                     ep_size=ep_size, ep_fsdp_size=world_size // ep_size)
        # Keep device helpers on CPU even when the host has an accelerator.
        with patch.object(Platform, 'get_local_device', return_value='cpu'), \
                patch.object(Platform, 'device_backend', return_value='gloo'), \
                patch.object(Torch, '_device_module', return_value=None):
            initialize(mode='local', global_device_mesh=mesh,
                       groups=[DeviceGroup(name='default', ranks=list(range(world_size)), device_type='cpu')])
            # Ray actors each expose one device, so every actor has LOCAL_RANK=0.
            os.environ['TWINKLE_MODE'] = 'ray'
            wrapper = TransformersModel(
                model_id=directory, device_mesh=mesh, strategy='native_fsdp', memory_efficient_init=True,
                mixed_precision='no', gradient_checkpointing=False, dtype=torch.float32,
                fsdp_config=({'expert_parallel': {'enabled': True, 'ep_size': ep_size}} if ep_size > 1 else {}))
            checkpoint_holder = [{name: tensor.detach().cpu().clone()
                                  for name, tensor in wrapper.model.state_dict().items()} if rank == 0 else None]
            dist.broadcast_object_list(checkpoint_holder, src=0)
            checkpoint = checkpoint_holder[0]
            lora = LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj'])
            if ep_size > 1:
                lora.target_parameters = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
            torch.manual_seed(31 + rank)
            wrapper.add_adapter_to_model('default', lora)
            wrapper.set_optimizer('AdamW', lr=1e-4)
            assert not wrapper._model_wrapped
            assert any(parameter.is_meta for parameter in wrapper.model.parameters()) == (rank != 0)

            experts = _detect_ep_expert_names(wrapper.model)
            expected_shapes = {}
            expected_replicated = {}
            for name, tensor in wrapper.model.named_parameters():
                if not is_saveable_adapter_key(name) or '.default.' not in name:
                    continue
                shape = list(tensor.shape)
                if name in experts:
                    shape[_ep_expert_state_dict_gather_dim(name)] *= ep_size
                elif rank == 0:
                    expected_replicated[name] = tensor.detach().cpu().clone()
                expected_shapes[name] = tuple(shape)
            expected_shapes = normalize_adapter_keys(expected_shapes, 'default')
            expected_replicated = normalize_adapter_keys(expected_replicated, 'default')

            # First model use: no forward may initialize FSDP before v0; EP-local weights stay
            # on meta until FSDP describes their shards (moving all experts first can OOM).
            with patch.object(native_fsdp, '_move_ep_module_to_device',
                              side_effect=AssertionError('EP weights must be sharded before materialization')):
                if export_first:
                    # Colocated RL publishes before its first forward or save.
                    exported = dict(wrapper._get_weight_generator(adapter_name='default', merge_and_sync=True))
                    assert exported.keys() == checkpoint.keys()
                    for name, tensor in exported.items():
                        assert not tensor.is_meta, name
                        torch.testing.assert_close(tensor, checkpoint[name], rtol=0, atol=0)
                path = wrapper.save('v0', output_dir=str(Path(directory) / 'snapshots'),
                                    adapter_name='default', save_optimizer=False)
            assert wrapper._model_wrapped
            assert all(not parameter.is_meta for parameter in wrapper.model.parameters())
            optimizer = wrapper.optimizer_group['default'].optimizer
            assert all(not parameter.is_meta for group in optimizer.param_groups for parameter in group['params'])
            # Deferred placement must preserve both replicated and expert weights.
            for name, tensor in wrapper.model.state_dict().items():
                if is_lora_state_key(name):
                    continue
                actual = tensor.full_tensor() if hasattr(tensor, 'full_tensor') else tensor
                expected = checkpoint[_resolve_full_state_source_key(name, checkpoint)]
                if name in experts:
                    ep_rank = wrapper.strategy.ep_fsdp_device_mesh['ep'].get_local_rank()
                    expected = expected.chunk(ep_size, dim=0)[ep_rank]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            dist.barrier()
            saved = load_file(Path(path) / 'adapter_model.safetensors')
            assert {name: tuple(tensor.shape) for name, tensor in saved.items()} == expected_shapes
            assert all(torch.isfinite(tensor).all() for tensor in saved.values())
            for name, tensor in expected_replicated.items():
                torch.testing.assert_close(saved[name], tensor, rtol=0, atol=0)

            # A later publication must reuse the wrapped model and optimizer.
            next_path = wrapper.save('v1', output_dir=str(Path(directory) / 'snapshots'),
                                     adapter_name='default', save_optimizer=False)
            assert wrapper.optimizer_group['default'].optimizer is optimizer
            dist.barrier()
            next_saved = load_file(Path(next_path) / 'adapter_model.safetensors')
            assert next_saved.keys() == saved.keys()
            for name, tensor in saved.items():
                torch.testing.assert_close(next_saved[name], tensor, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('ep_size,export_first', [(1, False), (2, False), (4, False), (1, True)],
                         ids=['fsdp2', 'fsdp4-ep2-epfsdp2', 'fsdp4-ep4-epfsdp1', 'fsdp2-initial-weight-export'])
def test_initial_adapter_snapshot_materializes_all_ranks(tmp_path, ep_size, export_first):
    _make_checkpoint(tmp_path, ep_size)
    world_size = 4 if ep_size > 1 else 2
    context = torch.multiprocessing.spawn(_save_initial_snapshot, args=(str(tmp_path), ep_size, export_first),
                                          nprocs=world_size, join=False)
    try:
        deadline = time.monotonic() + 60
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('Initial FSDP adapter snapshot did not finish within 60 seconds')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def _start_dsv4_tenants(rank, directory, world_size, node_count):
    import torch.distributed as dist
    from peft import LoraConfig
    from twinkle import DeviceGroup, DeviceMesh, Platform, initialize
    from twinkle.kernel.ops.ep.loop import LoopEpExpertsGmm
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel
    from twinkle.model.transformers.strategy.native_fsdp import _detect_ep_expert_names
    from twinkle.utils.framework import Torch

    os.environ.update(RANK=str(rank), LOCAL_RANK='0', WORLD_SIZE=str(world_size))
    dist.init_process_group('gloo', init_method=(directory / 'pg').as_uri(), rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_sizes(world_size=world_size, fsdp_size=world_size, device_type='cpu',
                                     ep_size=2, ep_fsdp_size=world_size // 2)
        targets = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
        node_size = world_size // node_count
        loading_source = rank % node_size == 0
        with patch.object(Platform, 'get_local_device', return_value='cpu'), \
                patch.object(Platform, 'device_backend', return_value='gloo'), \
                patch('twinkle.kernel.ops.ep._IMPLS', [LoopEpExpertsGmm()]), \
                patch('twinkle.model.transformers.strategy.native_fsdp.socket.gethostname',
                      return_value=f'node-{rank // node_size}'), \
                patch.object(Torch, '_device_module', return_value=None):
            initialize(mode='local', global_device_mesh=mesh,
                       groups=[DeviceGroup(name='default', ranks=list(range(world_size)), device_type='cpu')])
            os.environ['TWINKLE_MODE'] = 'ray'
            torch.manual_seed(41)
            host = MultiLoraTransformersModel(
                model_id=str(directory), device_mesh=mesh, strategy='native_fsdp', memory_efficient_init=True,
                mixed_precision='no', dtype=torch.float32, gradient_checkpointing=False, max_loras=2, max_r=2,
                target_modules=['q_a_proj'], target_parameters=targets if world_size == 2 else None,
                fsdp_config={'expert_parallel': {'enabled': True}})
            expert_config = LoraConfig(r=2, lora_alpha=4, target_modules=['q_a_proj'], target_parameters=targets)
            host.add_adapter_to_model('a', expert_config)
            manager = host.multi_adapter
            assert not host._model_wrapped
            assert all(p.is_meta == (not loading_source) for p in host.model.parameters())
            assert not manager.loras[0].lora_A_weights and not host.task_head_slots._initial_weights
            for wrapper in manager.target_parameter_manager.wrappers:
                assert not wrapper._initial_lora_A
                if loading_source:
                    with torch.no_grad():
                        for i, a in enumerate(wrapper.lora_A.values()):
                            for expert, row in enumerate(a):
                                row.fill_(10 * i + expert + 1)
            source = [host.model.state_dict() if rank == 0 else None]
            dist.broadcast_object_list(source, src=0)
            # Public entry point materializes both slots, including the unassigned one.
            if node_count > 1:
                host.remove_adapter('a')
                host.add_adapter_to_model('a', expert_config)
            host.set_optimizer('AdamW', lr=.001, adapter_name='a')
            assert host._model_wrapped and host.strategy._rank0_pre_ep_full_state_dict is None
            ep_rank = host.strategy.ep_fsdp_device_mesh['ep'].get_local_rank()
            experts = _detect_ep_expert_names(host.model)
            for name, param in host.model.state_dict().items():
                expected = source[0][name]
                if name in experts:
                    expected = expected.chunk(2, dim=0)[ep_rank]
                actual = param.full_tensor() if hasattr(param, 'full_tensor') else param
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            host.add_adapter_to_model('b', expert_config)
            host.set_optimizer('AdamW', lr=.001, adapter_name='b')
            with host._adapter_context('a'):
                ids = torch.tensor([[0, 1, 2, 3]])
                logits = host.model(input_ids=ids, use_cache=False).logits
                torch.testing.assert_close(logits.detach(), torch.load(directory / 'reference.pt', weights_only=True))
                logits.sum().backward()
            optimizer = host.optimizer_group['a'].optimizer
            optimizer.step()
            targets_a = manager.target_parameter_manager.parameters_for_tenant('a')
            targets_b = manager.target_parameter_manager.parameters_for_tenant('b')
            assert all(p in optimizer.state for p in targets_a)
            assert all(p.grad is None for p in targets_b)
            slot = manager.target_parameter_manager.tenant_to_slot['a']
            updated = manager.target_parameter_manager.wrappers[0].lora_B[slot]
            updated = updated.full_tensor() if hasattr(updated, 'full_tensor') else updated
            assert torch.count_nonzero(updated) > 0
            optimizer.zero_grad()
            host.remove_adapter('a')
            for name, param in host.model.named_parameters():
                if 'lora_' not in name:
                    continue
                expected = source[0][name]
                if name in experts:
                    expected = expected.chunk(2, dim=0)[ep_rank]
                actual = param.full_tensor() if hasattr(param, 'full_tensor') else param
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if world_size == 2:
                host.add_adapter_to_model('a', expert_config)
                _train_and_save_dsv4_tenants(host, directory)
    finally:
        dist.destroy_process_group()


def _train_and_save_dsv4_tenants(host, directory):
    from safetensors.torch import load_file

    checkpoints = {}
    for tenant, labels in [('a', [1, 2, 3, 4]), ('b', [4, 3, 2, 1])]:
        host.set_processor('InputProcessor', padding_side='right', adapter_name=tenant)
        host.set_loss('CrossEntropyLoss', adapter_name=tenant)
        host.set_optimizer('AdamW', lr=.001, adapter_name=tenant)
        inputs = [{'input_ids': [0, 1, 2, 3], 'labels': labels}]
        host.forward_backward(inputs=inputs, adapter_name=tenant)
        host.clip_grad_and_step(adapter_name=tenant)
        path = Path(host.save(tenant, output_dir=str(directory / 'adapters'), adapter_name=tenant, save_optimizer=False))
        assert not (path / 'optimizer.pt').exists()
        state = load_file(path / 'adapter_model.safetensors')
        assert all(key.startswith('base_model.model.model.layers.') for key in state)
        expert_factors = [value for name, value in state.items() if '.experts.' in name]
        assert len(expert_factors) == 4
        assert all(value.size(0) == 4 for value in expert_factors)
        assert all(value.count_nonzero() for value in expert_factors)
        checkpoints[tenant] = state

    # Load each file into the other tenant's slot and compare every dense and expert weight.
    assert checkpoints['a'].keys() == checkpoints['b'].keys()
    for key in checkpoints['a']:
        if '.experts.' in key and '.lora_B.' in key:
            assert not torch.equal(checkpoints['a'][key], checkpoints['b'][key])
    for source, destination in [('a', 'b'), ('b', 'a')]:
        host.load(source, output_dir=str(directory / 'adapters'), adapter_name=destination)
        actual = host.get_state_dict(adapter_name=destination)
        assert actual.keys() == checkpoints[source].keys()
        for key, expected in checkpoints[source].items():
            torch.testing.assert_close(actual[key], expected, rtol=0, atol=0)


@pytest.mark.parametrize('world_size,node_count', [(2, 1), (4, 1), (4, 2)],
                         ids=['ep2', 'ep2-fsdp2', 'ep2-fsdp2-two-nodes'])
def test_memory_efficient_dsv4_multilora_startup(tmp_path, world_size, node_count):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    config_cls = pytest.importorskip('transformers.models.deepseek_v4.configuration_deepseek_v4').DeepseekV4Config
    config = config_cls(vocab_size=32, hidden_size=8, moe_intermediate_size=4, num_hidden_layers=1,
                        num_attention_heads=2, head_dim=8, q_lora_rank=4, o_lora_rank=4, o_groups=1,
                        n_routed_experts=4, num_experts_per_tok=2, num_nextn_predict_layers=0,
                        partial_rotary_factor=.5, layer_types=['sliding_attention'])
    model = AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        model.model.layers[0].mlp.gate.tid2eid.copy_(torch.arange(64).reshape(32, 2) % 4)
        logits = model(input_ids=torch.tensor([[0, 1, 2, 3]]), use_cache=False).logits
    torch.save(logits, tmp_path / 'reference.pt')
    model.save_pretrained(tmp_path)
    tokenizer = Tokenizer(WordLevel({f'w{i}': i for i in range(32)}, unk_token='w0'))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='w0', pad_token='w0').save_pretrained(tmp_path)
    torch.multiprocessing.spawn(_start_dsv4_tenants, args=(tmp_path, world_size, node_count), nprocs=world_size)

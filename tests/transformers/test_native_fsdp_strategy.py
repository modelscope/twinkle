# Copyright (c) ModelScope Contributors. All rights reserved.
import os
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from twinkle.model.transformers.strategy import native_fsdp
from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
from twinkle.model.transformers.transformers import TransformersModel


@pytest.mark.parametrize('rank', range(4))
def test_ray_loading_source_uses_node_membership_instead_of_device_index(rank):
    # Interleaved ranks on two nodes, all with their own visible device 0.
    hosts = ['node-a', 'node-b', 'node-a', 'node-b']
    local_ranks = [index for index, host in enumerate(hosts) if host == hosts[rank]]

    def gather(result, host):
        assert host == hosts[rank]
        result[:] = hosts

    with patch.dict(os.environ, {'TWINKLE_MODE': 'ray', 'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8'}), \
            patch.object(native_fsdp.dist, 'get_rank', return_value=rank), \
            patch.object(native_fsdp.dist, 'get_world_size', return_value=4), \
            patch.object(native_fsdp.socket, 'gethostname', return_value=hosts[rank]), \
            patch.object(native_fsdp.dist, 'all_gather_object', side_effect=gather):
        assert native_fsdp._get_local_rank_info() == (rank, 4, local_ranks[0], local_ranks)
        strategy = NativeFSDPStrategy()
        assert strategy.is_pretrained_loading_source() == (rank == local_ranks[0])
        assert os.environ['LOCAL_RANK'] == '0'


@pytest.mark.parametrize('rank', range(4))
def test_torchrun_loading_source_keeps_local_rank_topology(rank):
    with patch.dict(os.environ, {'TWINKLE_MODE': 'local', 'LOCAL_RANK': str(rank % 2), 'LOCAL_WORLD_SIZE': '2'}), \
            patch.object(native_fsdp.dist, 'get_rank', return_value=rank), \
            patch.object(native_fsdp.dist, 'get_world_size', return_value=4), \
            patch.object(native_fsdp.dist, 'all_gather_object') as gather:
        source = rank - rank % 2
        assert native_fsdp._get_local_rank_info() == (rank, 4, source, [source, source + 1])
        gather.assert_not_called()


@pytest.mark.parametrize('rank', [0, 1])
def test_pre_ep_capture_only_keeps_the_loading_sources_real_weights(rank):
    strategy = NativeFSDPStrategy(device_mesh=SimpleNamespace(ep_size=1), memory_efficient_init=True,
                                  enable_ep=False)
    with torch.device('cpu' if rank == 0 else 'meta'):
        model = torch.nn.Linear(4, 4)
    with patch.object(native_fsdp, '_get_local_rank_info', return_value=(rank, 2, 0, [0, 1])):
        strategy.capture_pre_ep_state_if_needed(model, enable_ep=True)
    assert strategy._pre_ep_state_captured
    if rank == 0:
        assert strategy._rank0_pre_ep_full_state_dict.keys() == model.state_dict().keys()
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(strategy._rank0_pre_ep_full_state_dict[name], tensor)
            assert strategy._rank0_pre_ep_full_state_dict[name].data_ptr() == tensor.data_ptr()
    else:
        assert strategy._rank0_pre_ep_full_state_dict == {}


def test_single_rank_native_fsdp_places_model_on_local_device():
    device_mesh = MagicMock()
    device_mesh.mesh_dim_names = None
    model = MagicMock()
    moved_model = MagicMock()
    model.to.return_value = moved_model
    strategy = NativeFSDPStrategy(device_mesh=device_mesh, enable_ep=False)

    with patch(
            'twinkle.model.transformers.strategy.native_fsdp.Platform.get_local_device',
            return_value='cuda:0',
    ):
        wrapped_model, wrapped_optimizer = strategy.wrap_model(model)

    model.to.assert_called_once_with(torch.device('cuda:0'))
    assert wrapped_model is moved_model
    assert wrapped_optimizer is None


@pytest.mark.parametrize('tenant_count', [1, 2])
def test_lazy_wrapping_rebinds_each_tenants_optimizer_without_other_parameters(tenant_count):
    original = torch.nn.ParameterDict({name: torch.nn.Parameter(torch.ones(2)) for name in ('a', 'b', 'base')})
    replacement = torch.nn.ParameterDict({name: torch.nn.Parameter(torch.ones(2)) for name in original})
    groups = {
        name: SimpleNamespace(optimizer=torch.optim.Adam([{'params': [original[name]], 'param_names': [name]}], lr=0.1))
        for name in ('a', 'b')[:tenant_count]
    }
    mesh = MagicMock()
    mesh.mesh_dim_names = None
    strategy = NativeFSDPStrategy(device_mesh=mesh, enable_ep=False)
    wrapper = SimpleNamespace(model=original, optimizer_group=groups, strategy=strategy,
                              model_arch={'language_model': [], 'vision_tower': [], 'aligner': []},
                              _model_wrapped=False, _model_prepared=False,
                              _enable_expert_parallel=False, sp_strategy=None,
                              _maybe_apply_expert_parallel=lambda: None, _ensure_sp_strategy=lambda: None,
                              _ensure_gdn_padding_free_patch=lambda: None,
                              _rebind_lr_scheduler=TransformersModel._rebind_lr_scheduler,
                              register_mm_forward_hook=lambda group: None)
    # An instance method, unlike the static _rebind_lr_scheduler above: the shell is not a
    # TransformersModel, so the descriptor never binds and self has to be passed explicitly.
    wrapper._prepare_model_for_training = lambda: TransformersModel._prepare_model_for_training(wrapper)
    with patch.object(original, 'to', return_value=replacement), patch(
            'twinkle.model.transformers.strategy.native_fsdp.Platform.get_local_device', return_value='cpu'):
        TransformersModel._lazy_wrap_model(wrapper)
    assert wrapper.model is replacement
    for name, group in groups.items():
        params = group.optimizer.param_groups[0]['params']
        assert len(params) == 1 and params[0] is replacement[name]
        replacement[name].grad = torch.ones_like(replacement[name])
        group.optimizer.step()
        assert not torch.equal(replacement[name], original[name])
    torch.testing.assert_close(replacement['base'], torch.ones(2))
    if tenant_count == 1:
        torch.testing.assert_close(replacement['b'], torch.ones(2))


@pytest.mark.parametrize('optimizer_cls', ['SGD', torch.optim.SGD])
@pytest.mark.parametrize('momentum', [0.0, 0.9])
def test_ep_sgd_updates_mixed_sharded_and_local_parameters(tmp_path, optimizer_cls, momentum):
    import importlib

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    dist.init_process_group('gloo', init_method=(tmp_path / 'rendezvous').as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh('cpu', (1,))
        reference = [torch.nn.Parameter(torch.arange(start, start + 4, dtype=torch.float32).reshape(2, 2))
                     for start in (0, 4)]
        # EP-FSDP1 experts stay local, while the shared parameters are FSDP DTensors.
        params = [torch.nn.Parameter(distribute_tensor(reference[0].detach().clone(), mesh, [Shard(0)])),
                  torch.nn.Parameter(reference[1].detach().clone())]
        kwargs = {'lr': 0.1, 'momentum': momentum, 'weight_decay': 0.2}
        expected_optimizer = torch.optim.SGD(reference, foreach=False, **kwargs)
        strategy = NativeFSDPStrategy(enable_ep=True)
        optimizer = torch.optim.SGD(params, **strategy.adjust_optimizer_kwargs(optimizer_cls, kwargs))
        sgd_module = importlib.import_module('torch.optim.sgd')
        # Reproduce accelerator auto-selection on CPU without mocking DTensor operations.
        with patch.object(sgd_module, '_default_to_fused_or_foreach', return_value=(False, True)):
            for step in range(1, 4):
                for index, (param, expected) in enumerate(zip(params, reference)):
                    grad = torch.full_like(expected, (step + index) * 0.1)
                    param.grad = (distribute_tensor(grad.clone(), mesh, [Shard(0)])
                                  if isinstance(param, DTensor) else grad.clone())
                    expected.grad = grad
                optimizer.step()
                expected_optimizer.step()
                for param, expected in zip(params, reference):
                    actual = param.to_local() if isinstance(param, DTensor) else param
                    torch.testing.assert_close(actual, expected)
                    if momentum:
                        buffer = optimizer.state[param]['momentum_buffer']
                        actual_buffer = buffer.to_local() if isinstance(buffer, DTensor) else buffer
                        expected_buffer = expected_optimizer.state[expected]['momentum_buffer']
                        torch.testing.assert_close(actual_buffer, expected_buffer)
    finally:
        dist.destroy_process_group()


@pytest.fixture
def head_sharding():
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), mixed_precision='bf16', enable_ep=False)
    with patch('twinkle.model.transformers.strategy.native_fsdp._build_fsdp_mesh',
               return_value=MagicMock()), \
         patch('twinkle.model.transformers.strategy.native_fsdp.fully_shard') as fully_shard:
        yield strategy, fully_shard


def test_builtin_score_head_remains_in_root_fsdp_group(head_sharding):
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4).to(torch.bfloat16)
    model.score = torch.nn.Linear(4, 2).to(torch.bfloat16)
    strategy, fully_shard = head_sharding
    strategy.wrap_model(model)

    fully_shard.assert_called_once()
    assert fully_shard.call_args.args[0] is model
    assert fully_shard.call_args.kwargs['mp_policy'].param_dtype is torch.bfloat16


def test_nonmaster_save_ignores_empty_gathered_optimizer_state(tmp_path):
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), enable_ep=False)
    model = torch.nn.Linear(3, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with patch('twinkle.model.transformers.strategy.native_fsdp.Platform.is_master', return_value=False), \
            patch('torch.distributed.checkpoint.state_dict.get_optimizer_state_dict', return_value={}) as get_state, \
            patch('torch.save') as save:
        strategy.save_optimizer_checkpoint(model, optimizer, str(tmp_path / 'optimizer.pt'))

    get_state.assert_called_once()
    save.assert_not_called()


@pytest.mark.parametrize('writer', [True, False])
def test_ep_checkpoint_preserves_live_adam_slots(tmp_path, writer):
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), enable_ep=False)
    mesh = {'ep': MagicMock(), 'ep_fsdp': MagicMock()}
    strategy.ep_fsdp_device_mesh = mesh
    mesh['ep'].get_local_rank.return_value = 0
    mesh['ep'].size.return_value = 2
    mesh['ep_fsdp'].get_local_rank.return_value = 0 if writer else 1
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    moment = optimizer.state[model.weight]['exp_avg']
    module = 'twinkle.model.transformers.strategy.native_fsdp'
    with patch(f'{module}._detect_ep_expert_names', return_value={'experts.lora_A.default.weight'}), \
            patch(f'{module}.torch_util.to_local_tensor', side_effect=lambda value: value.clone()):
        strategy.save_optimizer_checkpoint(model, optimizer, str(tmp_path / 'optimizer.pt'))
    assert optimizer.state[model.weight]['exp_avg'] is moment
    optimizer.step()


def test_optimizer_restore_accepts_lazy_state_for_unused_parameters(tmp_path):
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), enable_ep=False)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model[0](torch.ones(2, 3)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    with patch('twinkle.model.transformers.strategy.native_fsdp.Platform.is_master', return_value=True):
        strategy.save_optimizer_checkpoint(model, optimizer, str(tmp_path / 'optimizer.pt'))
    state = torch.load(tmp_path / 'optimizer.pt', weights_only=True)
    assert state['state']['1.weight'] == {}

    cold = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
    cold_optimizer = torch.optim.Adam(cold.parameters(), lr=1e-3)
    prepare_options = strategy._prepare_optimizer_state_dict_options

    def cpu_options(*, for_load):
        options = prepare_options(for_load=for_load)
        options.broadcast_from_rank0 = False
        return options

    with patch.object(strategy, '_prepare_optimizer_state_dict_options', side_effect=cpu_options), \
            patch('twinkle.model.transformers.strategy.native_fsdp.Platform.is_master', return_value=True):
        strategy.load_optimizer_checkpoint(cold, cold_optimizer, str(tmp_path / 'optimizer.pt'))
    assert cold_optimizer.state[cold[0].weight]['step'].item() == 1
    assert not cold_optimizer.state[cold[1].weight]

    corrupted = deepcopy(state)
    del corrupted['state']['0.weight']
    torch.save(corrupted, tmp_path / 'corrupted.pt')
    with patch.object(strategy, '_prepare_optimizer_state_dict_options', side_effect=cpu_options), \
            patch('twinkle.model.transformers.strategy.native_fsdp.Platform.is_master', return_value=True), \
            pytest.raises((KeyError, RuntimeError), match='0.weight'):
        strategy.load_optimizer_checkpoint(cold, cold_optimizer, str(tmp_path / 'corrupted.pt'))


def test_nonmaster_restores_lazy_slots_from_broadcast_metadata():
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), enable_ep=False)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model(torch.ones(2, 3)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()

    def broadcast_empty_states(payload, src):
        assert src == 0
        payload[:] = [None, {'1.weight'}]

    with patch('twinkle.model.transformers.strategy.native_fsdp.Platform.is_master', return_value=False), \
            patch('twinkle.model.transformers.strategy.native_fsdp.dist.is_initialized', return_value=True), \
            patch('twinkle.model.transformers.strategy.native_fsdp.dist.broadcast_object_list',
                  side_effect=broadcast_empty_states), \
            patch('torch.distributed.checkpoint.state_dict.set_optimizer_state_dict') as set_state:
        strategy.load_optimizer_checkpoint(model, optimizer, '/unused')

    set_state.assert_called_once()
    assert optimizer.state[model[0].weight]
    assert not optimizer.state[model[1].weight]


def test_fp32_task_head_is_sharded_as_separate_precision_group(head_sharding):
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4).to(torch.bfloat16)
    model.task_head = torch.nn.Linear(4, 1)
    model.task_head.keep_fp32 = True
    model.scoring_head = model.task_head
    model.standard_head = torch.nn.Linear(4, 1).to(torch.bfloat16)
    model.task_heads = {'': model.standard_head}
    strategy, fully_shard = head_sharding
    strategy.wrap_model(model)

    assert fully_shard.call_count == 2
    head_call, model_call = fully_shard.call_args_list
    assert head_call.args[0] is model.task_head
    assert head_call.kwargs['mp_policy'].param_dtype is None
    assert head_call.kwargs['mp_policy'].reduce_dtype is None
    assert model_call.args[0] is model
    assert model_call.kwargs['mp_policy'].param_dtype is torch.bfloat16
    assert model.task_head.bias.dtype is torch.float32
    assert model.standard_head.weight.dtype is torch.bfloat16


@pytest.fixture(params=[False, True], ids=['no-process-group', 'gloo-single-rank'])
def initialized_process_group(request, tmp_path):
    assert not torch.distributed.is_initialized()
    if request.param:
        torch.distributed.init_process_group(
            'gloo', init_method=(tmp_path / 'rendezvous').as_uri(), rank=0, world_size=1)
    try:
        yield request.param
    finally:
        if request.param:
            torch.distributed.destroy_process_group()


def test_single_rank_optimizer_resume(tmp_path, initialized_process_group):
    from twinkle import DeviceMesh

    assert torch.distributed.is_initialized() == initialized_process_group
    torch.manual_seed(4)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    inputs = torch.randn(4, 3)

    def step(network, optim):
        optim.zero_grad()
        network(inputs).square().mean().backward()
        optim.step()

    step(model, optimizer)
    restored = deepcopy(model)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.2, foreach=False)
    strategy = NativeFSDPStrategy(device_mesh=DeviceMesh.from_sizes(fsdp_size=1, device_type='cpu'))
    checkpoint = str(tmp_path / 'optimizer.pt')
    strategy.save_optimizer_checkpoint(model, optimizer, checkpoint)
    strategy.load_optimizer_checkpoint(restored, restored_optimizer, checkpoint)
    assert restored_optimizer.param_groups[0]['lr'] == optimizer.param_groups[0]['lr']
    for expected, actual in zip(optimizer.state.values(), restored_optimizer.state.values(), strict=True):
        for key in ['step', 'exp_avg', 'exp_avg_sq']:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    step(model, optimizer)
    step(restored, restored_optimizer)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_distributed_optimizer_load_keeps_rank_zero_broadcast():
    strategy = NativeFSDPStrategy(device_mesh=MagicMock(), enable_ep=False)
    with patch('torch.distributed.is_available', return_value=True), patch(
            'torch.distributed.is_initialized', return_value=True):
        load_options = strategy._prepare_optimizer_state_dict_options(for_load=True)
        save_options = strategy._prepare_optimizer_state_dict_options(for_load=False)
    assert load_options.broadcast_from_rank0
    assert not save_options.broadcast_from_rank0


def _ep_optimizer_resume_worker(rank, directory, port):
    import shutil
    from datetime import timedelta

    import torch.distributed as dist
    import torch_npu
    from torch.distributed.fsdp import fully_shard

    from twinkle import DeviceMesh

    from twinkle.utils import ensure_hccl_socket_env

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='4', LOCAL_WORLD_SIZE='4',
                      MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch_npu.npu.set_device(rank)
    device = torch.device('npu', rank)
    ensure_hccl_socket_env(port)
    dist.init_process_group('hccl', rank=rank, world_size=4, timeout=timedelta(seconds=120))
    try:
        mesh = DeviceMesh.from_sizes(fsdp_size=4, ep_size=2, device_type='npu')
        strategy = NativeFSDPStrategy(device_mesh=mesh)
        ep_mesh = strategy.ep_fsdp_device_mesh
        ep_rank = rank // 2
        assert ep_mesh['ep'].get_local_rank() == ep_rank
        assert ep_mesh['ep_fsdp'].size() == 2
        shared_mesh = mesh.to_torch_device_mesh()['fsdp']
        torch.manual_seed(42)
        model = torch.nn.Module()
        model.attn = torch.nn.Module()
        model.attn.lora_A = torch.nn.Linear(16, 16, bias=False)
        model.mlp = torch.nn.Module()
        model.mlp._ep_patched = True
        model.mlp.experts = torch.nn.Module()
        model.mlp.experts.lora_B = torch.nn.Linear(16, 16, bias=False)
        model.to(device=device, dtype=torch.bfloat16)
        reference = deepcopy(model)
        baseline = torch.optim.AdamW(reference.parameters(), lr=0.01, foreach=False)

        def shard(module, lr):
            fully_shard(module.mlp.experts.lora_B, mesh=ep_mesh['ep_fsdp'])
            fully_shard(module.attn.lora_A, mesh=shared_mesh)
            assert module.mlp.experts.lora_B.weight.to_local().shape == (8, 16)
            assert module.attn.lora_A.weight.to_local().shape == (4, 16)
            return torch.optim.AdamW(module.parameters(), lr=lr, foreach=False)

        # Different row gradients expose missing or duplicated shards even within one EP rank.
        rows = torch.arange(1, 17, device=device, dtype=torch.float32).bfloat16()
        inputs = torch.ones(1, 16, device=device, dtype=torch.bfloat16)

        def update(module, optim, scale):
            optim.zero_grad(set_to_none=True)
            shared = module.attn.lora_A(inputs * scale)
            expert = module.mlp.experts.lora_B(inputs * (scale + 3 * ep_rank + 1))
            ((shared + expert) * rows).float().sum().backward()
            optim.step()

        optimizer = shard(model, 0.01)
        for gradient in (1., -2.):
            update(reference, baseline, gradient)
            update(model, optimizer, gradient)

        path = str(directory / 'optimizer.pt')
        strategy.save_optimizer_checkpoint(model, optimizer, path)
        dist.barrier()
        saved = torch.load(path if ep_rank == 0 else path + '.ep1', map_location='cpu', weights_only=True)
        assert (saved['twinkle_ep_size'], saved['twinkle_ep_rank']) == (2, ep_rank)

        resumed = deepcopy(reference)
        restored = shard(resumed, 0.2)
        strategy.load_optimizer_checkpoint(resumed, restored, path)
        assert restored.param_groups[0]['lr'] == 0.01
        for name, param in resumed.named_parameters():
            expected = baseline.state[reference.get_parameter(name)]
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(saved['state'][name][key], expected[key].cpu(), rtol=0, atol=0)
                actual = restored.state[param][key]
                if key != 'step':
                    actual = actual.full_tensor()
                torch.testing.assert_close(actual, expected[key], rtol=0, atol=0)

        update(reference, baseline, -5.)
        update(resumed, restored, -5.)
        for name, param in resumed.named_parameters():
            torch.testing.assert_close(param.full_tensor(), reference.get_parameter(name), rtol=0, atol=0)

        no_ep = NativeFSDPStrategy(device_mesh=DeviceMesh.from_sizes(fsdp_size=4, device_type='npu'))
        with pytest.raises(ValueError, match='requires actor EP size 2'):
            no_ep.load_optimizer_checkpoint(resumed, restored, path)

        # Swap both shards so all ranks reject the checkpoint before DCP collectives.
        bad = str(directory / 'wrong.pt')
        if rank == 0:
            shutil.copyfile(path + '.ep1', bad)
            shutil.copyfile(path, bad + '.ep1')
        dist.barrier()
        with pytest.raises(ValueError, match=f'Wrong expert optimizer shard for EP rank {ep_rank}'):
            strategy.load_optimizer_checkpoint(resumed, restored, bad)
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.accel(4, backend='hccl')
def test_ep_optimizer_resume(tmp_path):
    from twinkle.utils.network import find_free_port

    torch.multiprocessing.spawn(_ep_optimizer_resume_worker, args=(tmp_path, find_free_port()), nprocs=4)

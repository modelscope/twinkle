import os
import pytest
import sys
import torch
import types
from contextlib import contextmanager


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


@contextmanager
def _check_expert_kernel_device(device):
    from unittest.mock import patch

    if device.type == 'cpu':
        from twinkle.kernel.ops.ep.loop import LoopEpExpertsGmm
        with patch('twinkle.kernel.ops.ep._IMPLS', [LoopEpExpertsGmm()]):
            yield
        return

    import torch_npu

    with patch.object(torch_npu, 'npu_grouped_matmul', wraps=torch_npu.npu_grouped_matmul) as gmm:
        yield
    assert gmm.called, f'EP experts on {device} did not run npu_grouped_matmul'
    for call in gmm.call_args_list:
        inputs, weights = call.args[:2]
        assert all(t.device == device for t in (*inputs, *weights))


def _dsv4_ep_fsdp_worker(rank, root, device_type, port=None):
    from copy import deepcopy
    from datetime import timedelta
    import torch.distributed as dist
    from peft import LoraConfig
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Shard
    from transformers import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4SparseMoeBlock
    from twinkle.model.multi_lora_target_parameters import TargetParameterLoraManager
    from twinkle.model.transformers.moe.expert_parallel import apply_expert_parallel

    if device_type == 'npu':
        import torch_npu  # noqa: F401
        from twinkle.utils import ensure_hccl_socket_env

        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE='4', WORLD_SIZE='4',
                          MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
        ensure_hccl_socket_env(port)
        torch.npu.set_device(rank)
        device = torch.device('npu', rank)
        dist.init_process_group('hccl', timeout=timedelta(minutes=3))
    else:
        device = torch.device('cpu')
        dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                                timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh(device_type, (2, 2), mesh_dim_names=('ep', 'ep_fsdp'))
        dtype = torch.bfloat16 if device_type == 'npu' else torch.float32
        hidden_size = 64 if device_type == 'npu' else 8
        torch.manual_seed(17)
        model = torch.nn.Module()
        config = DeepseekV4Config(vocab_size=8, hidden_size=hidden_size, moe_intermediate_size=hidden_size // 2,
                                  n_routed_experts=2, num_experts_per_tok=1, num_hidden_layers=1,
                                  mlp_layer_types=['hash_moe'])
        model.mlp = DeepseekV4SparseMoeBlock(config, 0)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=.25)
            model.mlp.gate.tid2eid[:, 0] = torch.arange(8) % 2
        model.requires_grad_(False)
        model.to(dtype=dtype)
        reference = deepcopy(model)
        model.to(device)
        targets = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
        adapter = LoraConfig(r=2, lora_alpha=2, target_modules=[], target_parameters=targets)
        managers = []
        for host in (model, reference):
            manager = TargetParameterLoraManager(max_loras=2, max_r=2)
            manager.patch(host, targets)
            for i, tenant in enumerate(('a', 'b')):
                manager.acquire(tenant, f'lora_{i}', adapter)
                with torch.no_grad():
                    for param in manager.parameters_for_tenant(tenant):
                        param.fill_(.1 * (i + 1))
            managers.append(manager)
        apply_expert_parallel(model, None, ep_fsdp_device_mesh=mesh)
        fully_shard(model.mlp.experts, mesh=mesh['ep_fsdp'], shard_placement_fn=lambda p: Shard(1))
        ids = torch.tensor([[0, 1, 2, 3]])
        x = torch.randn(1, 4, hidden_size).to(dtype)
        local_ids, local_x = ids.to(device), x.to(device)
        # The BF16 grouped reductions can round differently from the CPU reference.
        tolerance = dict(rtol=.03, atol=.015625) if dtype == torch.bfloat16 else {}
        for tenant, sibling in (('a', 'b'), ('b', 'a')):
            with managers[1].adapter(tenant):
                expected = reference.mlp(x, input_ids=ids)
                expected.sum().backward()
            with managers[0].adapter(tenant), _check_expert_kernel_device(device):
                actual = model.mlp(local_x.detach().requires_grad_(), input_ids=local_ids)
                assert actual.device == device
                torch.testing.assert_close(actual.detach().cpu(), expected.detach(), **tolerance)
                actual.sum().backward()
            expert = mesh['ep'].get_local_rank()
            for actual_param, ref_param in zip(managers[0].parameters_for_tenant(tenant),
                                               managers[1].parameters_for_tenant(tenant)):
                # The same input is dispatched from each of the two EP ranks.
                assert actual_param.grad.device == device
                torch.testing.assert_close(actual_param.grad.full_tensor().cpu(), ref_param.grad[expert:expert + 1] * 2,
                                           **tolerance)
            assert all(p.grad is None for p in managers[0].parameters_for_tenant(sibling))
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


def test_dsv4_ep2_fsdp2_tenant_forward_backward(tmp_path):
    pytest.importorskip('transformers.models.deepseek_v4.modeling_deepseek_v4')
    torch.multiprocessing.spawn(_dsv4_ep_fsdp_worker, args=(tmp_path, 'cpu'), nprocs=4)


@pytest.mark.accel(4, backend='hccl')
def test_dsv4_ep2_fsdp2_tenant_forward_backward_npu(tmp_path):
    from twinkle.utils import find_free_port

    pytest.importorskip('transformers.models.deepseek_v4.modeling_deepseek_v4')
    port = find_free_port('127.0.0.1')
    torch.multiprocessing.spawn(_dsv4_ep_fsdp_worker, args=(tmp_path, 'npu', port), nprocs=4)

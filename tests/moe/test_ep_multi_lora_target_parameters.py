import pytest
import sys
import torch
import types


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


def _dsv4_ep_fsdp_worker(rank, root):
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

    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh('cpu', (2, 2), mesh_dim_names=('ep', 'ep_fsdp'))
        torch.manual_seed(17)
        model = torch.nn.Module()
        config = DeepseekV4Config(vocab_size=8, hidden_size=8, moe_intermediate_size=4, n_routed_experts=2,
                                  num_experts_per_tok=1, num_hidden_layers=1, mlp_layer_types=['hash_moe'])
        model.mlp = DeepseekV4SparseMoeBlock(config, 0)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=.25)
            model.mlp.gate.tid2eid[:, 0] = torch.arange(8) % 2
        model.requires_grad_(False)
        reference = deepcopy(model)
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
        x = torch.randn(1, 4, 8)
        for tenant, sibling in (('a', 'b'), ('b', 'a')):
            with managers[1].adapter(tenant):
                expected = reference.mlp(x, input_ids=ids)
                expected.sum().backward()
            with managers[0].adapter(tenant):
                actual = model.mlp(x.detach().requires_grad_(), input_ids=ids)
                torch.testing.assert_close(actual, expected)
                actual.sum().backward()
            expert = mesh['ep'].get_local_rank()
            for actual_param, ref_param in zip(managers[0].parameters_for_tenant(tenant),
                                               managers[1].parameters_for_tenant(tenant)):
                # The same input is dispatched from each of the two EP ranks.
                torch.testing.assert_close(actual_param.grad.full_tensor(), ref_param.grad[expert:expert + 1] * 2)
            assert all(p.grad is None for p in managers[0].parameters_for_tenant(sibling))
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


def test_dsv4_ep2_fsdp2_tenant_forward_backward(tmp_path):
    pytest.importorskip('transformers.models.deepseek_v4.modeling_deepseek_v4')
    torch.multiprocessing.spawn(_dsv4_ep_fsdp_worker, args=(tmp_path,), nprocs=4)

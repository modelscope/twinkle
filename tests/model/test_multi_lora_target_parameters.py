import copy
import pytest
import sys
import torch
import types
from packaging.version import Version
from peft import LoraConfig, __version__ as peft_version, get_peft_model
from peft.tuners.lora.layer import ParamWrapper
from peft.utils import set_peft_model_state_dict
from torch import nn

print(f"sys.path: {sys.path}")


class FakePackedExperts(nn.Module):

    def __init__(self, num_experts=2, hidden=4, intermediate=6, *, is_transposed=False):
        super().__init__()
        self.is_transposed = is_transposed
        if is_transposed:
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, intermediate * 2, hidden))
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate))
        else:
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate * 2))
            self.down_proj = nn.Parameter(torch.randn(num_experts, intermediate, hidden))

    def forward(self, x, expert_idx=0):
        gate_up = self.gate_up_proj[expert_idx]
        down = self.down_proj[expert_idx]
        if self.is_transposed:
            hidden = torch.nn.functional.linear(x, gate_up)
            gate, up = hidden.chunk(2, dim=-1)
            return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down)

        hidden = torch.nn.functional.linear(x, gate_up.T)
        gate, up = hidden.chunk(2, dim=-1)
        return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down.T)


class FakeModel(nn.Module):

    def __init__(self, *, is_transposed=False):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = FakePackedExperts(is_transposed=is_transposed)

    def forward(self, x, expert_idx=0):
        return self.mlp.experts(x, expert_idx=expert_idx)


class FakePeftModule:

    def __init__(self, peft_config, active_adapter):
        self.peft_config = peft_config
        self.active_adapter = active_adapter


def test_save_context_restores_peft_state_when_load_fails():
    from twinkle.model.multi_lora import LoraTenant, MultiLora

    original_config = {'lora_0': object(), 'lora_1': object()}
    modules = [
        FakePeftModule(original_config, 'lora_1'),
        FakePeftModule(original_config, 'lora_0'),
    ]
    multi_lora = MultiLora(max_loras=2, max_r=4)
    multi_lora.module = modules
    multi_lora.loras = [
        LoraTenant(
            index=0,
            adapter_name='lora_0',
            config=_make_target_cfg(),
            tenant_adapter_name='tenant',
            tenant_config=_make_target_cfg(),
        )
    ]

    with pytest.raises(RuntimeError, match='load failed'):
        with multi_lora.save_context('tenant') as adapter_name:
            assert adapter_name == 'lora_0'
            raise RuntimeError('load failed')

    assert [module.peft_config for module in modules] == [original_config, original_config]
    assert [module.active_adapter for module in modules] == ['lora_1', 'lora_0']


def test_peft_target_parameter_key_shapes_for_3d_experts():
    model = FakeModel()
    cfg = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=[],
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )

    peft_model = get_peft_model(model, cfg, adapter_name="default")
    state = peft_model.state_dict()
    lora_shapes = {key: tuple(state[key].shape) for key in state if "lora_" in key}

    # PEFT 0.19.1 corrected transpose detection for 3D target parameters.
    # The factor orientation changed; the reconstructed update must still
    # match the original parameter's shape and scaling on either version.
    if Version(peft_version) >= Version('0.19.1'):
        expected_shapes = {
            "base_model.model.mlp.experts.base_layer.lora_A.default.weight": (4, 12),
            "base_model.model.mlp.experts.base_layer.lora_B.default.weight": (4, 4),
            "base_model.model.mlp.experts.lora_A.default.weight": (4, 4),
            "base_model.model.mlp.experts.lora_B.default.weight": (6, 4),
        }
    else:
        expected_shapes = {
            "base_model.model.mlp.experts.base_layer.lora_A.default.weight": (4, 4),
            "base_model.model.mlp.experts.base_layer.lora_B.default.weight": (12, 4),
            "base_model.model.mlp.experts.lora_A.default.weight": (4, 6),
            "base_model.model.mlp.experts.lora_B.default.weight": (4, 4),
        }
    assert lora_shapes == expected_shapes
    wrappers = [module for module in peft_model.modules() if isinstance(module, ParamWrapper)]
    assert len(wrappers) == 2
    for wrapper in wrappers:
        with torch.no_grad():
            wrapper.lora_A['default'].weight.fill_(0.1)
            wrapper.lora_B['default'].weight.fill_(0.1)
        delta = wrapper.get_delta_weight('default')
        assert delta.shape == wrapper.get_param().shape
        # rank=2, alpha/rank=2: sum two products of 0.1 * 0.1, then scale.
        torch.testing.assert_close(delta, torch.full_like(delta, 0.04))


def _make_target_cfg(r=2):
    return LoraConfig(
        r=r,
        lora_alpha=r * 2,
        target_modules=[],
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )


def test_target_parameter_multi_lora_updates_only_active_adapter():
    from twinkle.model.multi_lora_target_parameters import TargetParameterLoraManager

    torch.manual_seed(0)
    model = FakeModel()
    manager = TargetParameterLoraManager(max_loras=2, max_r=4)
    manager.patch(model, target_parameters=_make_target_cfg().target_parameters)
    manager.acquire("adapter_a", "lora_0", _make_target_cfg(r=2))
    manager.acquire("adapter_b", "lora_1", _make_target_cfg(r=2))

    params_before = {name: param.detach().clone() for name, param in manager.named_slot_parameters("adapter_b")}

    opt = torch.optim.SGD(manager.parameters_for_tenant("adapter_a"), lr=0.1)
    with manager.adapter("adapter_a"):
        loss = model(torch.randn(3, 4), expert_idx=0).pow(2).mean()
    loss.backward()
    opt.step()

    for name, param in manager.named_slot_parameters("adapter_b"):
        assert torch.equal(param.detach(), params_before[name])


def test_multilora_releases_target_parameter_slot_to_initial_weights():
    from twinkle.model.multi_lora import LoraTenant, MultiLora

    torch.manual_seed(0)
    model = FakeModel()
    multi_lora = MultiLora(max_loras=2, max_r=4)
    multi_lora.module = model
    multi_lora.loras = [
        LoraTenant(index=0, adapter_name="lora_0", config=_make_target_cfg(r=4)),
        LoraTenant(index=1, adapter_name="lora_1", config=_make_target_cfg(r=4)),
    ]
    multi_lora.patch_target_parameters(model, _make_target_cfg().target_parameters)
    multi_lora.acquire_lora("adapter_a", _make_target_cfg(r=2))

    initial_a = {
        name: param.detach().clone()
        for name, param in multi_lora.target_parameter_manager.named_slot_parameters("adapter_a") if ".lora_A." in name
    }

    with torch.no_grad():
        for _, param in multi_lora.target_parameter_manager.named_slot_parameters("adapter_a"):
            param.add_(1.0)

    multi_lora.release_lora("adapter_a")

    for wrapper in multi_lora.target_parameter_manager.wrappers:
        for name, param in wrapper.named_slot_parameters("lora_0"):
            if ".lora_A." in name:
                assert torch.equal(param.detach(), initial_a[name])
            else:
                assert torch.count_nonzero(param.detach()) == 0


# Note: PEFT (Parameter-Efficient Fine-Tuning) does not natively support
# installing multiple LoRA slots on target parameters.
# def test_target_parameter_state_dict_loads_with_peft():
#     from twinkle.model.multi_lora_target_parameters import TargetParameterLoraManager

#     torch.manual_seed(0)
#     model = FakeModel()
#     base_state = copy.deepcopy(model.state_dict())
#     cfg = _make_target_cfg(r=2)
#     manager = TargetParameterLoraManager(max_loras=2, max_r=4)
#     manager.patch(model, target_parameters=cfg.target_parameters)
#     manager.acquire("adapter_a", "lora_0", cfg)

#     with torch.no_grad():
#         for _, param in manager.named_slot_parameters("adapter_a"):
#             param.uniform_(-0.1, 0.1)

#     inputs = torch.randn(3, 4)
#     with manager.adapter("adapter_a"):
#         expected = model(inputs, expert_idx=0)
#     state = manager.get_state_dict("adapter_a")

#     adapter_name = "default"
#     peft_model = FakeModel()
#     peft_model.load_state_dict(base_state)
#     peft_model = get_peft_model(peft_model, cfg, adapter_name=adapter_name)

#     # Load converted state_dict into PEFT model
#     set_peft_model_state_dict(peft_model, state, adapter_name=adapter_name)
#     with torch.no_grad():
#         actual = peft_model(inputs, expert_idx=0)

#     assert torch.allclose(actual, expected, atol=1e-6)


def _make_multilora_for_target_parameters(model):
    from twinkle.model.multi_lora import LoraTenant, MultiLora

    model.active_adapter = "lora_0"
    model.set_adapter = lambda adapter_name: setattr(model, "active_adapter", adapter_name)
    model.disable_adapter_layers = lambda: None
    model.enable_adapter_layers = lambda: None
    multi_lora = MultiLora(max_loras=2, max_r=4)
    multi_lora.module = model
    multi_lora.loras = [
        LoraTenant(index=0, adapter_name="lora_0", config=_make_target_cfg(r=4)),
        LoraTenant(index=1, adapter_name="lora_1", config=_make_target_cfg(r=4)),
    ]
    multi_lora.patch_target_parameters(model, _make_target_cfg().target_parameters)
    return multi_lora


def _make_dense_multilora_without_target_parameters():
    from twinkle.model.multi_lora import LoraTenant, MultiLora

    config = LoraConfig(r=2, lora_alpha=4, target_modules=['weight'])
    multi_lora = MultiLora(max_loras=1, max_r=4)
    multi_lora.module = nn.Linear(4, 4)
    multi_lora.loras = [
        LoraTenant(
            index=0,
            adapter_name='lora_0',
            config=config,
            tenant_adapter_name='dense',
            tenant_config=config,
        )
    ]

    class RejectTargetParameterState:

        def get_state_dict(self, tenant_adapter_name):
            raise KeyError(tenant_adapter_name)

        def set_state_dict(self, tenant_adapter_name, state_dict):
            raise KeyError(tenant_adapter_name)

    multi_lora.target_parameter_manager = RejectTargetParameterState()
    return multi_lora


def test_dense_multilora_get_state_dict_skips_target_parameter_manager():
    multi_lora = _make_dense_multilora_without_target_parameters()

    assert multi_lora.get_state_dict('dense') == {}


def test_dense_multilora_set_state_dict_skips_target_parameter_manager():
    multi_lora = _make_dense_multilora_without_target_parameters()

    multi_lora.set_state_dict('dense', {})


def test_multilora_state_dict_round_trips_target_parameters():
    torch.manual_seed(0)
    model = FakeModel()
    base_state = copy.deepcopy(model.state_dict())
    multi_lora = _make_multilora_for_target_parameters(model)
    multi_lora.acquire_lora("adapter_a", _make_target_cfg(r=2))

    with torch.no_grad():
        for _, param in multi_lora.target_parameter_manager.named_slot_parameters("adapter_a"):
            param.uniform_(-0.1, 0.1)

    inputs = torch.randn(3, 4)
    with multi_lora.adapter("adapter_a"):
        expected = model(inputs, expert_idx=0)
    state = multi_lora.get_state_dict("adapter_a")

    restored_model = FakeModel()
    restored_model.load_state_dict(base_state)
    restored = _make_multilora_for_target_parameters(restored_model)
    restored.acquire_lora("adapter_a", _make_target_cfg(r=2))
    restored.set_state_dict("adapter_a", state)

    with restored.adapter("adapter_a"):
        actual = restored_model(inputs, expert_idx=0)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_multilora_transformers_installs_target_parameters_once():
    from twinkle.model.multi_lora import LoraTenant, MultiLora

    if "zmq" not in sys.modules:
        sys.modules["zmq"] = types.SimpleNamespace(
            Context=object,
            Socket=object,
            RCVTIMEO=1,
            SNDTIMEO=2,
            LINGER=3,
        )
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    model = FakeModel()
    instance = MultiLoraTransformersModel.__new__(MultiLoraTransformersModel)
    nn.Module.__init__(instance)
    instance.model = model
    instance._model_wrapped = False
    instance._enable_expert_parallel = False
    instance.multi_adapter = MultiLora(max_loras=2, max_r=4)
    instance.multi_adapter.module = model
    instance.multi_adapter.loras = [
        LoraTenant(index=0, adapter_name="lora_0", config=_make_target_cfg(r=4)),
        LoraTenant(index=1, adapter_name="lora_1", config=_make_target_cfg(r=4)),
    ]

    cfg = _make_target_cfg(r=2)
    with pytest.raises(ValueError, match='missing_proj'):
        instance.multi_adapter.patch_target_parameters(model, ['mlp.experts.gate_up_proj', 'mlp.experts.missing_proj'])
    assert not instance.multi_adapter.target_parameter_manager.wrappers
    instance._ensure_target_parameter_lora_installed(cfg)
    instance.multi_adapter.acquire_lora("adapter_a", cfg)
    instance._model_wrapped = True  # A second client can arrive after the first starts training.
    instance._ensure_target_parameter_lora_installed(cfg)
    instance.multi_adapter.acquire_lora("adapter_b", cfg)

    assert len(instance.multi_adapter.target_parameter_manager.wrappers) == 2

    different_cfg = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=[],
        target_parameters=["mlp.experts.gate_up_proj"],
    )
    try:
        instance._ensure_target_parameter_lora_installed(different_cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("different target_parameters should be rejected")


def test_multilora_transformers_optimizer_includes_target_parameter_slots():
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    model = FakeModel()
    manager = _make_multilora_for_target_parameters(model)
    manager.acquire_lora("adapter_a", _make_target_cfg(r=2))

    instance = object.__new__(MultiLoraTransformersModel)
    instance.multi_adapter = manager
    instance.strategy = type("Strategy", (), {"unwrap_model": lambda _self, inner: inner})()
    instance.__dict__["model"] = model

    selected = instance._get_trainable_parameters("adapter_a")
    expected = dict(manager.target_parameter_manager.named_slot_parameters("adapter_a"))

    assert expected
    assert {id(value) for value in selected.values()} == {id(value) for value in expected.values()}


def test_target_parameter_only_adapter_does_not_require_linear_targets():
    from twinkle.model.multi_lora import MultiLora

    manager = MultiLora(max_loras=1, max_r=4)
    manager.module = FakeModel()

    manager.validate_tenant_target_modules([], target_parameters=_make_target_cfg().target_parameters)


def test_alternating_expert_lora_updates_are_isolated():
    torch.manual_seed(0)
    model = FakeModel()
    manager = _make_multilora_for_target_parameters(model)
    names = ("tenant_a", "tenant_b")
    slots = {}
    for name in names:
        manager.acquire_lora(name, _make_target_cfg(r=2))
        slots[name] = dict(manager.target_parameter_manager.named_slot_parameters(name))

    inputs = torch.randn(3, 4)
    for active, inactive in (names, names[::-1]):
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        optimizer = torch.optim.SGD(slots[active].values(), lr=0.1)
        with manager.adapter(active):
            model(inputs, expert_idx=0).square().mean().backward()
            optimizer.step()
        changed = {id(param) for name, param in model.named_parameters() if not torch.equal(param, before[name])}
        assert changed
        assert changed <= {id(param) for param in slots[active].values()}
        assert changed.isdisjoint(id(param) for param in slots[inactive].values())


def test_ep_partition_preserves_each_tenants_weights_and_freeze_mask():
    from twinkle.model.transformers.moe.expert_parallel import _shard_tensor_experts

    model = FakeModel()
    manager = _make_multilora_for_target_parameters(model)
    experts = model.mlp.experts
    with torch.no_grad():
        for index, (name, param) in enumerate(experts.named_parameters()):
            param.copy_(torch.arange(param.numel()).reshape_as(param) + index)
            param.requires_grad_('lora_0' in name)
    before = {name: (param.detach().clone(), param.requires_grad) for name, param in experts.named_parameters()}
    assert len(manager.target_parameter_manager.wrappers) == 2
    _shard_tensor_experts(experts, 1, 2)
    for name, param in experts.named_parameters():
        full, trainable = before[name]
        assert torch.equal(param, full[1:2])
        assert param.requires_grad == trainable


def _roundtrip_ep_tenant(rank, root):
    from datetime import timedelta
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from unittest.mock import patch

    from twinkle.model.transformers.moe.expert_parallel import _shard_tensor_experts
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy, Platform

    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh('cpu', (2, 1), mesh_dim_names=('ep', 'ep_fsdp'))
        model = FakeModel()
        manager = _make_multilora_for_target_parameters(model)
        manager.acquire_lora('a', _make_target_cfg())
        manager.acquire_lora('b', _make_target_cfg())
        experts = model.mlp.experts
        _shard_tensor_experts(experts, rank, rank + 1)
        model.mlp._ep_patched = True
        experts._ep_local_start, experts._ep_local_end, experts._ep_num_experts = rank, rank + 1, 2
        wrapper = object.__new__(MultiLoraTransformersModel)
        nn.Module.__init__(wrapper)
        wrapper.multi_adapter = manager
        wrapper.strategy = NativeFSDPStrategy(device_mesh=mesh, enable_ep=False)
        wrapper.strategy.ep_fsdp_device_mesh = mesh
        params = manager.target_parameter_manager.parameters_for_tenant('a')
        for w in manager.target_parameter_manager.wrappers:
            w.save_initial_weights()
        initial_a = params[0].detach().clone()
        with torch.no_grad():
            for param in params:
                param.fill_(rank + 1)
        other = manager.get_state_dict('b')
        with patch.object(Platform, 'get_local_device', return_value='cpu'), \
                patch.object(Platform, 'is_master', return_value=rank == 0), manager.adapter('a'):
            state = wrapper._get_adapter_state_dict_for_save('a')
            for value in state.values():
                assert value.shape[0] == 2 and torch.all(value[0] < value[1])
            manager.target_parameter_manager.validate_checkpoint('a', state)
            with pytest.raises(ValueError, match='all 2 experts'):
                manager.target_parameter_manager.validate_checkpoint('a', {k: v[:1] for k, v in state.items()})
            reference = [param.detach().clone() for param in params]
            with torch.no_grad():
                for param in params:
                    param.zero_()
            manager.set_state_dict('a', state)
            # A stores the active rank on axis 1, B on axis 2.
            axes = [1, 2] * len(manager.target_parameter_manager.wrappers)
            for param, expected, axis in zip(params, reference, axes):
                torch.testing.assert_close(param.narrow(axis, 0, 2), expected.narrow(axis, 0, 2))
        for key, value in manager.get_state_dict('b').items():
            torch.testing.assert_close(value, other[key])
        manager.release_lora('a')
        torch.testing.assert_close(params[0], initial_a)
    finally:
        dist.destroy_process_group()


def test_two_rank_expert_lora_weights_roundtrip(tmp_path):
    torch.multiprocessing.spawn(_roundtrip_ep_tenant, args=(tmp_path,), nprocs=2)

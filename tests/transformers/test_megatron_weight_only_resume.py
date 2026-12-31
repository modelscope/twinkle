# Copyright (c) ModelScope Contributors. All rights reserved.

import sys
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.base import TrainableModel
from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel
from twinkle.model.megatron.strategy.megatron import MegatronStrategy
from twinkle.model.multi_lora import MultiLora
from twinkle.model.optimizer_group import BaseOptimizerGroup


class MasterParameterOptimizer:
    """Use real Adam with the documented MCore model/master parameter contract."""
    def __init__(self, model_parameter):
        self.model_parameter = model_parameter
        self.master = torch.nn.Parameter(model_parameter.detach().float().clone())
        self.adam = torch.optim.Adam([self.master], lr=0.1)

    def reload_model_params(self):
        self.master.data.copy_(self.model_parameter)

    def step(self):
        self.master.grad = torch.ones_like(self.master)
        self.adam.step()
        self.model_parameter.data.copy_(self.master.to(self.model_parameter.dtype))


@pytest.mark.parametrize('model_class', [MegatronModel, MultiLoraMegatronModel])
def test_weights_only_load_refreshes_target_master_params_and_preserves_adam_state(tmp_path, model_class):
    parameter = torch.nn.Parameter(torch.tensor([7.], dtype=torch.bfloat16))
    optimizer = MasterParameterOptimizer(parameter)
    optimizer.step()
    before = deepcopy(optimizer.adam.state_dict())
    expected = MasterParameterOptimizer(torch.nn.Parameter(torch.tensor([2.], dtype=torch.bfloat16)))
    expected.adam.load_state_dict(deepcopy(before))
    expected.step()
    other = MasterParameterOptimizer(torch.nn.Parameter(torch.tensor([11.], dtype=torch.bfloat16)))
    group = BaseOptimizerGroup(optimizer=optimizer)

    def load_weights(*args, **kwargs):
        parameter.data.fill_(2.)

    bridge = SimpleNamespace(
        load_weights=load_weights, _convert_post_process=lambda *args: None, _peft_format=False,
        hf_score_key='score.weight', config=SimpleNamespace(task_type='causal_lm'))
    # Exercise the real optimizer refresh on the model class without starting a Megatron runtime.
    wrapper = object.__new__(model_class)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = [parameter]
    wrapper.strategy = SimpleNamespace(
        unwrap_model=lambda model: model, bridge=bridge, uses_fsdp=MegatronStrategy.uses_fsdp, ddp_config={})
    wrapper.optimizer_group = {'target': group, 'other': SimpleNamespace(optimizer=other)}
    wrapper.multi_adapter = SimpleNamespace(save_context=lambda adapter: nullcontext('slot'),
                                            hf_lora_key_context=lambda slot: nullcontext(), load_lora_converter=None)
    wrapper._get_default_group = lambda: 'target'
    wrapper._load_task_head_checkpoint = lambda *args, **kwargs: None
    if model_class is MultiLoraMegatronModel:
        wrapper._tenant_grads = {'target': {}, 'other': {}}
    wrapper.load(str(tmp_path), adapter_name='target', load_optimizer=False)
    if model_class is MultiLoraMegatronModel:
        assert wrapper._tenant_grads == {'other': {}}
    assert parameter.item() == 2.
    assert optimizer.adam.state_dict()['state'][0]['step'] == before['state'][0]['step']
    optimizer.step()
    torch.testing.assert_close(parameter, expected.model_parameter)
    assert other.master.item() == other.model_parameter.item() == 11.


def test_multi_lora_load_uses_the_same_target_modules_as_save(tmp_path, monkeypatch):
    class LoraParallelLinear(torch.nn.Linear):
        pass

    monkeypatch.setitem(sys.modules, 'mcore_bridge', SimpleNamespace(LoraParallelLinear=LoraParallelLinear))
    model = torch.nn.ModuleDict({'linear_qkv': LoraParallelLinear(1, 1), 'linear_proj': LoraParallelLinear(1, 1)})
    adapters = MultiLora()
    adapters.module = [model]
    adapters.loras = [SimpleNamespace(adapter_name='slot', tenant_config=SimpleNamespace(target_modules=['linear_qkv']))]
    adapters.save_context = lambda _: nullcontext('slot')
    checkpoint = {'linear_qkv.lora_A.weight': torch.tensor([[2.]])}

    def load_weights(models, directory, **kwargs):
        for name, layer in models[0].named_modules():
            if isinstance(layer, LoraParallelLinear):
                layer.weight.data.copy_(checkpoint[f'{name}.lora_A.weight'])

    bridge = SimpleNamespace(load_weights=load_weights, _convert_post_process=lambda *args: None,
                             _peft_format=False, hf_score_key='score.weight',
                             config=SimpleNamespace(task_type='causal_lm'))
    wrapper = SimpleNamespace(model=[model], strategy=SimpleNamespace(unwrap_model=lambda layers: layers, bridge=bridge),
                              optimizer_group={}, multi_adapter=adapters, _tenant_grads={},
                              _load_task_head_from_adapter=lambda *args: False,
                              _load_task_head_checkpoint=lambda *args: None)
    # The dispatcher the model classes inherit (the stub replaces only its two collaborators).
    wrapper._load_task_head = TrainableModel._load_task_head.__get__(wrapper)

    original_proj = model['linear_proj'].weight.detach().clone()
    MultiLoraMegatronModel.load(wrapper, str(tmp_path), adapter_name='target')

    assert model['linear_qkv'].weight.item() == 2.
    torch.testing.assert_close(model['linear_proj'].weight, original_proj)
    assert isinstance(model['linear_proj'], LoraParallelLinear)


@pytest.mark.parametrize('api', ['legacy', 'current'])
def test_mcore_optimizer_save_uses_versioned_torch_dist_strategy(tmp_path, monkeypatch, api):
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from megatron.core import dist_checkpointing
    from megatron.core import parallel_state as mpu

    captured = {}

    def record(strategy, async_save, **kwargs):
        captured.update(strategy=strategy, async_save=async_save, **kwargs)

    def legacy_save(state_dict, checkpoint_dir, sharded_strategy=None, common_strategy=None,
                    validate_access_integrity=True, async_sharded_save=False,
                    preprocess_common_before_consistancy_check=None):
        record(sharded_strategy, async_sharded_save)

    def current_save(state_dict, checkpoint_dir, sharded_strategy=None, common_strategy=None,
                     validate_access_integrity=True, async_sharded_save=False,
                     preprocess_common_before_consistancy_check=None, content_metadata=None,
                     async_strategy='nvrx'):
        record(sharded_strategy, async_sharded_save, metadata=content_metadata, async_strategy=async_strategy)

    monkeypatch.setattr(dist_checkpointing, 'save', legacy_save if api == 'legacy' else current_save)
    monkeypatch.setattr(mpu, 'get_data_parallel_world_size', lambda **kwargs: 1)
    metadata = {'sharded': True, 'distrib_optim_sharding_type': 'dp_reshardable'}
    wrapper = SimpleNamespace(
        model=object(),
        strategy=SimpleNamespace(get_sharded_sd_metadata=lambda: metadata),
        _generate_state_dict=lambda **kwargs: {'optimizer': {}},
    )
    optimizer = SimpleNamespace(cur_step=1, optimizer=object(), lr_scheduler=None)

    MegatronModel._save_mcore_optimizer(
        wrapper, str(tmp_path), optimizer, no_save_rng=True, thread_count=3, async_save=True)

    assert captured['strategy'].backend == 'torch_dist'
    assert captured['strategy'].version == 1
    assert captured['strategy'].thread_count == 3
    assert captured['async_save'] is False
    if api == 'current':
        assert captured['metadata'] == {'sharded': True, 'distrib_optim_sharding_type': 'dp_reshardable'}
        assert captured['async_strategy'] == 'mcore'
    else:
        assert 'metadata' not in captured
        assert 'async_strategy' not in captured
    assert (tmp_path / 'latest_checkpointed_iteration.txt').read_text() == '1'


def test_prune_frozen_sharded_entries_keeps_only_trainable_entries():
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor

    from twinkle.model.megatron.lora_export import prune_frozen_sharded_entries

    trainable = torch.nn.Parameter(torch.ones(2), requires_grad=True)
    frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    def sharded(key, tensor):
        return ShardedTensor(
            key=key,
            data=tensor,
            dtype=tensor.dtype,
            local_shape=tuple(tensor.shape),
            global_shape=tuple(tensor.shape),
            global_offset=(0, ),
            axis_fragmentations=(1, ),
        )

    state = {
        'decoder.layers.0.linear.weight': sharded('frozen', frozen),
        'decoder.layers.0.linear.lora_A.default.weight': sharded('trainable', trainable),
        'decoder.layers.0._extra_state': ShardedObject('extra', {'x': 1}, (1, ), (0, )),
        'empty_branch': {'only_frozen': sharded('frozen2', frozen)},
    }
    pruned = prune_frozen_sharded_entries(state)
    assert 'decoder.layers.0.linear.weight' not in pruned
    assert 'decoder.layers.0.linear.lora_A.default.weight' in pruned
    assert pruned['decoder.layers.0.linear.lora_A.default.weight'].data is trainable
    assert 'decoder.layers.0._extra_state' in pruned
    assert 'empty_branch' not in pruned


def test_prune_frozen_sharded_entries_handles_nested_factory_payload():
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory

    from twinkle.model.megatron.lora_export import prune_frozen_sharded_entries

    trainable = torch.nn.Parameter(torch.ones(2), requires_grad=True)
    frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    def sharded(key, tensor):
        return ShardedTensor(
            key=key,
            data=tensor,
            dtype=tensor.dtype,
            local_shape=tuple(tensor.shape),
            global_shape=tuple(tensor.shape),
            global_offset=(0, ),
            axis_fragmentations=(1, ),
        )

    def factory(key, tensor):
        return ShardedTensorFactory(key, tensor, lambda *args: {}, lambda *args: None)

    state = {
        'frozen_factory': factory('f', sharded('nested_frozen', frozen)),
        'trainable_factory': factory('t', sharded('nested_trainable', trainable)),
    }
    pruned = prune_frozen_sharded_entries(state)
    assert 'frozen_factory' not in pruned
    assert 'trainable_factory' in pruned


def test_generate_state_dict_rejects_all_pruned_trainable_only_state():
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    sharded = ShardedTensor(
        key='frozen',
        data=frozen,
        dtype=frozen.dtype,
        local_shape=tuple(frozen.shape),
        global_shape=tuple(frozen.shape),
        global_offset=(0, ),
        axis_fragmentations=(1, ),
    )
    model = SimpleNamespace(sharded_state_dict=lambda **kwargs: {'frozen': sharded})
    wrapper = SimpleNamespace(strategy=SimpleNamespace(unwrap_model=lambda models: models))
    with pytest.raises(RuntimeError, match='trainable_only'):
        MegatronModel._generate_state_dict(
            wrapper, [model], save_optim=False, save_rng=False, trainable_only=True)


def test_mixed_precision_optimizer_checkpoint_uses_the_actual_main_param_order():
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    from twinkle.model.megatron.megatron import _align_distributed_optimizer_param_order

    low = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    head = torch.nn.Parameter(torch.ones(3))
    master = torch.nn.Parameter(low.float().clone())
    distributed = object.__new__(DistributedOptimizer)
    distributed.model_float16_groups = [[low]]
    distributed.model_fp32_groups = [[head]]
    distributed.model_param_group_index_map = {low: (0, 0), head: (0, 1)}
    distributed.optimizer = torch.optim.Adam([head, master])
    distributed.ddp_config = SimpleNamespace(use_custom_fsdp=False)
    distributed.config = SimpleNamespace(
        use_precision_aware_optimizer=False, use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)

    _align_distributed_optimizer_param_order(SimpleNamespace(chained_optimizers=[distributed]))

    for param, expected in [(low, master), (head, head)]:
        assert distributed._get_main_param_and_optimizer_states(param)['param'] is expected


def test_mcore_persisted_classifier_config(monkeypatch):
    pytest.importorskip('megatron.core', reason='requires the optional Megatron backend')
    from twinkle import Platform
    from twinkle.model.megatron.bridge.mcore import MCoreBridgeBackend

    bridge = SimpleNamespace(
        hf_to_mcore_config=lambda config: {
            'hf_model_type': 'qwen2', 'untie_embeddings_and_output_weights': False,
        },
    )
    monkeypatch.setitem(sys.modules, 'mcore_bridge', bridge)
    monkeypatch.setitem(
        sys.modules, 'mcore_bridge.model',
        SimpleNamespace(get_mcore_model_type=lambda model_type: model_type,
                        get_model_meta=lambda model_type: SimpleNamespace(config_cls=lambda **kwargs: kwargs)))
    monkeypatch.setattr(Platform, 'get_platform', lambda: SimpleNamespace(
        configure_model_config=lambda config: None))
    strategy = SimpleNamespace(
        params_type='float32',
        sequence_parallel=False,
        variable_seq_lengths=False,
        mixed_precision='bf16')
    hf_config = SimpleNamespace(architectures=['Qwen2ForSequenceClassification'], num_labels=3)

    config = MCoreBridgeBackend().build_model_config(
        hf_config, {}, strategy, untie_embeddings_and_output_weights=False)

    assert config['task_type'] == 'seq_cls'
    assert config['num_labels'] == 3
    assert config['untie_embeddings_and_output_weights'] is True
    with pytest.raises(ValueError, match='task_type'):
        MCoreBridgeBackend().build_model_config(hf_config, {}, strategy, task_type='causal_lm')
    with pytest.raises(ValueError, match='num_labels'):
        MCoreBridgeBackend().build_model_config(hf_config, {}, strategy, num_labels=2)


def test_merged_weight_generator_does_not_reference_missing_export_kwargs(monkeypatch):
    """The merged generator runs outside get_hf_state_dict and must not touch its locals."""
    from contextlib import nullcontext

    import twinkle.model.megatron.megatron as megatron_mod

    model = object.__new__(MegatronModel)
    model.strategy = SimpleNamespace(unwrap_model=lambda models: models)
    model.model = []
    model._get_default_group = lambda: 'default'
    tensor = torch.ones(1)
    model.get_hf_state_dict = lambda **kwargs: iter([('layer.weight', tensor)])
    monkeypatch.setattr(megatron_mod, 'merged_lora_adapters', lambda models: nullcontext())
    assert list(
        model._get_weight_generator(adapter_name='default', base_sync_done=True, merge_and_sync=True)
    ) == [('layer.weight', tensor)]

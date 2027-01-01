# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
from types import SimpleNamespace

import pytest
import torch


def _build(tmp_path, monkeypatch, task):
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from tests.server.integration.cs_tasks.task_models import (encoded_batch, prepare_models,
                                                               tiny_backbone)
    from twinkle import Platform, initialize
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')
    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    initialize(mode='local')
    # paths['embedding'] is the plain causal backbone: the attached-head deployment.
    paths = prepare_models(tiny_backbone(tmp_path / 'source'), tmp_path / 'bases')
    targets = ['q_proj', 'v_proj']
    batch = encoded_batch('seq_cls', AutoTokenizer.from_pretrained(paths['embedding']))
    if task == 'value':
        # Token-level float labels on the response half, plus aligned RL inputs.
        width = max(len(row['input_ids']) for row in batch)
        for row in batch:
            half = max(1, len(row['input_ids']) // 2)
            row['labels'] = [-100.0] * half + [1.0] * (len(row['input_ids']) - half)
        old_values = [[0.0] * width for _ in batch]
        returns = [[1.0] * width for _ in batch]
    else:
        old_values = returns = None

    def build():
        return MultiLoraTransformersModel(
            model_id=paths['embedding'], mixed_precision='no', gradient_checkpointing=False,
            max_loras=2, max_r=8, target_modules=targets,
            task=task, num_labels=3 if task == 'seq_cls' else 1)

    def add(model, name):
        model.add_adapter_to_model(name, LoraConfig(r=4, lora_alpha=8, target_modules=targets))
        model.set_processor('InputProcessor', padding_side='right', adapter_name=name)
        if task == 'seq_cls':
            model.set_loss('SeqClsLoss', problem_type='single_label_classification',
                           num_labels=3, adapter_name=name)
        elif task == 'reranker':
            model.set_loss('PointwiseRerankerLoss', adapter_name=name)
        else:
            model.set_loss('PPOValueLoss', adapter_name=name)
        model.set_optimizer('Adam', lr=1e-3, adapter_name=name)

    def step(model, name):
        model.forward_backward(inputs=copy.deepcopy(batch), task=task, adapter_name=name,
                               **({} if old_values is None else
                                  dict(old_values=old_values, returns=returns)))
        model.clip_grad_and_step(adapter_name=name)

    def read(model, name):
        return model.forward_only(inputs=copy.deepcopy(batch), task=task, return_logits=True,
                                  adapter_name=name)['logits'].detach().clone()

    return build, add, step, read, paths


@pytest.mark.parametrize('task', ['seq_cls', 'reranker', 'value'])
def test_attached_head_checkpoint_roundtrip(tmp_path, monkeypatch, task):
    from safetensors.torch import load_file

    build, add, step, read, _ = _build(tmp_path, monkeypatch, task)
    model = build()
    add(model, 'a')
    initial = read(model, 'a')
    initial_head = _head_params(model, 'a')
    for _ in range(3):
        step(model, 'a')
    trained = read(model, 'a')
    assert not torch.equal(initial, trained)
    # The head itself must train: an optimizer parameter view that missed the head slot
    # would leave every "output moved" signal to the LoRA alone.
    trained_head = _head_params(model, 'a')
    assert any(not torch.equal(initial_head[k], trained_head[k]) for k in initial_head)
    optimizer_names = set()
    for group in model.optimizer_group['a'].optimizer.param_groups:
        optimizer_names.update(group.get('param_names', []))
    assert any(name.startswith('task_head_slot_') for name in optimizer_names), \
        sorted(optimizer_names)[:8]

    saved = model.save('trained', output_dir=str(tmp_path), adapter_name='a')
    # Unified format: the head rides the adapter's modules_to_save keys (normalized on disk),
    # not a separate task_head.safetensors sidecar. The head is written under the family's native
    # head name (native_classification_head_spec), mirroring its bias, so it matches a native head.
    import json
    import os
    from twinkle.model.tasks import native_classification_head_spec
    assert not os.path.exists(f'{saved}/task_head.safetensors')
    adapter_state = load_file(f'{saved}/adapter_model.safetensors')
    spec = native_classification_head_spec(model.hf_config)
    save_name = spec['name'] if spec is not None else 'classifier'
    head_keys = {f'base_model.model.{save_name}.weight'}
    if spec is None or spec['bias']:
        head_keys.add(f'base_model.model.{save_name}.bias')
    assert head_keys <= set(adapter_state)
    cfg = json.load(open(f'{saved}/adapter_config.json'))
    assert save_name in (cfg.get('modules_to_save') or [])
    slot = model.task_head_slots.bindings['a']
    host = model._task_head_host()
    saved_head = dict(model.task_head_slots.head_of('a', host).named_parameters())
    for key in head_keys:
        leaf = key.split('.')[-1]
        tensor = adapter_state[key]
        # The file carries the tenant's label count; the slot keeps the full capacity.
        rows = tensor.shape[0]
        torch.testing.assert_close(tensor, saved_head[f'classifier.{leaf}'].detach()[:rows], rtol=0, atol=0)
        
    # A fresh tenant on a released slot must restore BOTH the LoRA and the head:
    # the released slot is back at build-time weights, so the fresh tenant reads as initial.
    model.remove_adapter('a')
    add(model, 'c')
    torch.testing.assert_close(read(model, 'c'), initial, rtol=0, atol=0)
    model.load(saved, adapter_name='c')
    torch.testing.assert_close(read(model, 'c'), trained, rtol=0, atol=0)
    step(model, 'c')
    step(model, 'c')
    continued = read(model, 'c')
    model.load(saved, adapter_name='c')
    torch.testing.assert_close(read(model, 'c'), trained, rtol=0, atol=0)
    assert not torch.equal(continued, trained)

    # A cold worker reaches the same trained state from the checkpoint alone.
    cold = build()
    add(cold, 'a')
    cold.load(saved, adapter_name='a')
    torch.testing.assert_close(read(cold, 'a'), trained, rtol=0, atol=0)

    # Legacy checkpoint: head in a task_head.safetensors sidecar, NOT in the adapter keys.
    # The sidecar fallback restores the head; the LoRA base restores from the adapter.
    legacy = f'{tmp_path}/legacy'
    import shutil
    shutil.copytree(saved, legacy)
    import os
    from safetensors.torch import save_file
    legacy_adapter = load_file(f'{legacy}/adapter_model.safetensors')
    legacy_head = {}
    for key in list(legacy_adapter):
        if key.startswith('base_model.model.score.'):
            leaf = key.split('.')[-1]
            legacy_head[f'task_head.classifier.{leaf}'] = legacy_adapter.pop(key)
    save_file(legacy_adapter, f'{legacy}/adapter_model.safetensors')
    save_file(legacy_head, f'{legacy}/task_head.safetensors')
    legacy_model = build()
    add(legacy_model, 'a')
    legacy_model.load(legacy, adapter_name='a')
    # The sidecar fallback restores the trained head, so the legacy checkpoint scores as trained.
    torch.testing.assert_close(read(legacy_model, 'a'), trained, rtol=0, atol=0)


def test_head_checkpoint_rejected_on_slotless_host(tmp_path, monkeypatch):
    build, add, _, _, paths = _build(tmp_path, monkeypatch, 'seq_cls')
    headed = build()
    add(headed, 'a')
    for _ in range(2):
        headed.forward_backward(
            inputs=_encoded(tmp_path, paths), task='seq_cls', adapter_name='a')
        headed.clip_grad_and_step(adapter_name='a')
    saved = headed.save('trained', output_dir=str(tmp_path), adapter_name='a')
    assert _head_state(saved)

    from peft import LoraConfig
    from tests.server.integration.cs_tasks.task_models import encoded_batch, prepare_models, \
        tiny_backbone
    from twinkle import Platform, initialize
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    plain = MultiLoraTransformersModel(
        model_id=paths['embedding'], mixed_precision='no', gradient_checkpointing=False,
        max_loras=2, max_r=8, target_modules=['q_proj', 'v_proj'])
    plain.add_adapter_to_model('a', LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj']))
    with pytest.raises(ValueError, match='binds no task-head slot'):
        plain.load(saved, adapter_name='a')
    # The LoRA base itself restored fine; only the head had nowhere to land.
    assert plain.multi_adapter.find_lora_by_tenant('a') is not None


def _head_params(model, adapter_name):
    head = model.task_head_slots.head_of(adapter_name, model._task_head_host())
    return {k: p.detach().clone() for k, p in head.named_parameters()}


def _encoded(tmp_path, paths):
    from transformers import AutoTokenizer
    from tests.server.integration.cs_tasks.task_models import encoded_batch
    return copy.deepcopy(encoded_batch('seq_cls', AutoTokenizer.from_pretrained(paths['embedding'])))


def _head_state(saved):
    from safetensors.torch import load_file
    state = load_file(f'{saved}/adapter_model.safetensors')
    assert 'base_model.model.score.weight' in set(state)
    return state


def test_megatron_optimizer_context_keeps_the_bound_head(tmp_path):
    """The tenant name reaches the head pattern; the physical LoRA slot name must not,
    or the head misses every optimizer build."""
    import torch.nn as nn
    from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel
    from twinkle.model.multi_lora import MultiLoraTaskHeadSlots

    lora_a = nn.Parameter(torch.zeros(2, 2))
    lora_b = nn.Parameter(torch.zeros(2, 2))
    head_w = nn.Parameter(torch.zeros(3, 2))
    head_b = nn.Parameter(torch.zeros(3))
    other_head_w = nn.Parameter(torch.zeros(3, 2))
    base_w = nn.Parameter(torch.zeros(2, 2))
    for parameter in (lora_a, lora_b, head_w, head_b, other_head_w, base_w):
        parameter.requires_grad_(True)

    # named_parameters as the wrapped megatron module reports them: slot-physical LoRA
    # names, slot-named heads, and the frozen base.
    module = SimpleNamespace(named_parameters=lambda prefix='', recurse=True, **kw: iter([
        ('model.0.lora_A.lora_0.weight', lora_a),
        ('model.0.lora_B.lora_0.weight', lora_b),
        ('model.0.task_head_slot_0.seq_cls.classifier.weight', head_w),
        ('model.0.task_head_slot_0.seq_cls.classifier.bias', head_b),
        ('model.0.task_head_slot_1.seq_cls.classifier.weight', other_head_w),
        ('model.0.self_attention.linear_qkv.weight', base_w),
    ]))
    slots = MultiLoraTaskHeadSlots(2)
    slots.bindings['tenant_a'] = 0  # the tenant binds slot 0; LoRA lives in physical lora_0
    slots.tenant_kinds['tenant_a'] = 'seq_cls'

    class FakeLora:
        adapter_name = 'lora_0'

    wrapper = SimpleNamespace(
        model=[module],
        task_head_slots=slots,
        multi_adapter=SimpleNamespace(find_lora_by_tenant=lambda tenant: FakeLora()),
    )
    with MultiLoraMegatronModel.optimizer_context(wrapper, 'tenant_a'):
        seen = dict(module.named_parameters())
    assert set(seen) == {'model.0.lora_A.lora_0.weight', 'model.0.lora_B.lora_0.weight',
                         'model.0.task_head_slot_0.seq_cls.classifier.weight',
                         'model.0.task_head_slot_0.seq_cls.classifier.bias'}, sorted(seen)


def test_megatron_stashed_gradients_survive_another_tenants_request():
    """Between requests a tenant's gradients sit in its own stash: the shared mcore grad
    buffer is zeroed and all-reduced as a whole, so another tenant's request must not wipe
    them, and a second backward must resume from the accumulated ones."""
    import torch.nn as nn
    from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel

    def slot_param():
        parameter = nn.Parameter(torch.zeros(2, 2))
        parameter.main_grad = torch.zeros(2, 2)  # a view of the shared buffer, as mcore DDP sets it
        return parameter

    mine, mine_b, theirs = slot_param(), slot_param(), slot_param()
    module = SimpleNamespace(named_parameters=lambda prefix='', recurse=True, **kw: iter([
        ('model.0.lora_A.lora_0.weight', mine),
        ('model.0.lora_B.lora_0.weight', mine_b),
        ('model.0.lora_A.lora_1.weight', theirs),
    ]))
    wrapper = SimpleNamespace(
        model=[module],
        task_head_slots=None,
        _tenant_grads={},
        optimizer_group={'tenant_a': SimpleNamespace(pending_failed=False)},
        multi_adapter=SimpleNamespace(find_lora_by_tenant=lambda tenant: SimpleNamespace(adapter_name='lora_0')),
    )
    # The real optimizer view: the tenant is lora_0 only, so the stash must leave lora_1 alone.
    wrapper.optimizer_context = lambda tenant: MultiLoraMegatronModel.optimizer_context(wrapper, tenant)
    # _stashed_gradients wraps every buffer write in the real gradient-io guards.
    for name in ('_tenant_gradient_io', '_distributed_training_scope'):
        setattr(wrapper, name, getattr(MultiLoraMegatronModel, name).__get__(wrapper))

    with MultiLoraMegatronModel._stashed_gradients(wrapper, 'tenant_a'):
        mine.main_grad.add_(1)
        theirs.main_grad.add_(5)
    assert mine.main_grad.count_nonzero() == 0  # parked, so no other tenant's request touches it
    assert theirs.main_grad[0, 0] == 5  # not this tenant's to park or zero
    with MultiLoraMegatronModel._stashed_gradients(wrapper, 'tenant_a'):
        assert mine.main_grad[0, 0] == 1  # restored
        mine.main_grad.add_(1)
    assert mine.main_grad.count_nonzero() == 0
    with MultiLoraMegatronModel._stashed_gradients(wrapper, 'tenant_a'):
        assert mine.main_grad[0, 0] == 2


def test_single_model_attached_head_trains(tmp_path, monkeypatch):
    """The single-model attached head must reach the optimizer: dict-held modules never
    appear in named_parameters, so the LoRA pattern misses them."""
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from tests.server.integration.cs_tasks.task_models import encoded_batch, prepare_models, \
        tiny_backbone
    from twinkle import Platform, initialize
    from twinkle.model.transformers.transformers import TransformersModel

    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')
    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    initialize(mode='local')
    paths = prepare_models(tiny_backbone(tmp_path / 'source'), tmp_path / 'bases')
    batch = encoded_batch('seq_cls', AutoTokenizer.from_pretrained(paths['embedding']))
    model = TransformersModel(model_id=paths['embedding'], mixed_precision='no',
                              gradient_checkpointing=False)
    model.add_adapter_to_model('a', LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj']),
                               task='seq_cls', num_labels=3)
    model.set_processor('InputProcessor', padding_side='right', adapter_name='a')
    model.set_loss('SeqClsLoss', problem_type='single_label_classification', num_labels=3,
                   adapter_name='a')
    model.set_optimizer('Adam', lr=1e-3, adapter_name='a')
    names = []
    for group in model.optimizer_group['a'].optimizer.param_groups:
        names += group.get('param_names', [])
    assert any(name.startswith('task_head.') for name in names), sorted(names)[:8]
    host = model.strategy.unwrap_model(model.model)
    head = host.task_heads['a']
    before = {k: p.detach().clone() for k, p in head.named_parameters()}
    for _ in range(3):
        model.forward_backward(inputs=copy.deepcopy(batch), task='seq_cls', adapter_name='a')
        model.clip_grad_and_step(adapter_name='a')
    after = {k: p.detach().clone() for k, p in head.named_parameters()}
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_single_model_unified_head_survives_both_load_entries(tmp_path, monkeypatch):
    """A single (non-multi-tenant) model's attached head rides the adapter's modules_to_save keys.
    Both load entries -- add_adapter_to_model(dir) and load(dir) -- must write it back into the
    rebuilt head; a legacy sidecar still restores; a native-head model is left to peft."""
    import json
    import shutil

    from peft import LoraConfig
    from safetensors.torch import load_file, save_file

    from tests.server.integration.cs_tasks.task_models import prepare_models, tiny_backbone
    from twinkle import Platform, initialize
    from twinkle.model.tasks import native_classification_head_spec
    from twinkle.model.transformers.transformers import TransformersModel

    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')
    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    initialize(mode='local')
    paths = prepare_models(tiny_backbone(tmp_path / 'source'), tmp_path / 'bases')
    targets = ['q_proj', 'v_proj']
    known = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64) / 1000
    # Exactly representable in float32, so the reloaded LoRA values compare bit-exactly.
    lora_fill = 0.25

    def build(base):
        return TransformersModel(model_id=base, mixed_precision='no', gradient_checkpointing=False)

    def lora_cfg(**kwargs):
        return LoraConfig(r=4, lora_alpha=8, target_modules=targets, lora_dropout=0.0, **kwargs)

    def mark(model, adapter):
        head = model._attached_head(adapter)
        assert head is not None
        with torch.no_grad():
            head.classifier.weight.copy_(known)
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                parameter.data.fill_(lora_fill)

    def restored(model, adapter):
        head = model._attached_head(adapter)
        lora = [p.detach().flatten()[0].item() for n, p in model.named_parameters() if 'lora_B' in n]
        return torch.equal(head.classifier.weight.detach().cpu(), known) and bool(lora) \
            and all(value == lora_fill for value in lora)

    # A unified checkpoint off the plain causal backbone (no native head class -> attached head).
    model = build(paths['embedding'])
    model.add_adapter_to_model('default', lora_cfg(), is_trainable=True, task='seq_cls', num_labels=3)
    mark(model, 'default')
    saved = model.save('ckpt', output_dir=str(tmp_path), adapter_name='default')
    spec = native_classification_head_spec(model.hf_config)
    save_name, has_bias = (spec['name'], spec['bias']) if spec else ('classifier', True)
    adapter_state = load_file(f'{saved}/adapter_model.safetensors')
    head_keys = {f'base_model.model.{save_name}.weight'} | ({f'base_model.model.{save_name}.bias'} if has_bias else set())
    assert head_keys <= set(adapter_state)
    assert not os.path.exists(f'{saved}/task_head.safetensors')

    # add_adapter_to_model(dir): the head is rebuilt, then restored from the unified keys.
    from_dir = build(paths['embedding'])
    from_dir.add_adapter_to_model('default', saved, is_trainable=False, task='seq_cls', num_labels=3)
    assert restored(from_dir, 'default')

    # load(dir): the head already hangs on the model; the unified keys overwrite it.
    by_load = build(paths['embedding'])
    by_load.add_adapter_to_model('default', lora_cfg(), is_trainable=False, task='seq_cls', num_labels=3)
    by_load.load(saved, adapter_name='default')
    assert restored(by_load, 'default')

    # Legacy sidecar: the same head weights, moved out of the adapter into task_head.safetensors.
    legacy = str(tmp_path / 'legacy')
    shutil.copytree(saved, legacy)
    sidecar = {f'task_head.classifier.{key.split(".")[-1]}': adapter_state.pop(key) for key in head_keys}
    save_file(adapter_state, f'{legacy}/adapter_model.safetensors')
    save_file(sidecar, f'{legacy}/task_head.safetensors')
    config = json.load(open(f'{legacy}/adapter_config.json'))
    config['modules_to_save'] = None
    json.dump(config, open(f'{legacy}/adapter_config.json', 'w'))
    from_legacy = build(paths['embedding'])
    from_legacy.add_adapter_to_model('default', legacy, is_trainable=False, task='seq_cls', num_labels=3)
    assert restored(from_legacy, 'default')

    # Native head (Qwen2ForSequenceClassification): peft owns modules_to_save; the twinkle head
    # restore must leave those keys alone on both entries.
    native = build(paths['seq_cls'])
    native.add_adapter_to_model('default', lora_cfg(task_type='SEQ_CLS', modules_to_save=['score']), is_trainable=True)
    with torch.no_grad():
        native.strategy.unwrap_model(native.model).base_model.model.score.weight.copy_(known)
    saved_native = native.save('ckpt_native', output_dir=str(tmp_path), adapter_name='default')
    reloaded = build(paths['seq_cls'])
    reloaded.add_adapter_to_model('default', saved_native, is_trainable=False)
    reloaded.load(saved_native, adapter_name='default')
    score = reloaded.strategy.unwrap_model(reloaded.model).base_model.model.score
    assert torch.equal(score.weight.detach().cpu(), known)


def _megatron_head_wrapper(chunk):
    """One-chunk MegatronModel-shaped object with the real head-checkpoint methods bound
    (SimpleNamespace cannot take a __class__ swap; unbound methods bind to any object)."""
    from twinkle.model.megatron.megatron import MegatronModel
    wrapper = SimpleNamespace(
        model=[chunk],
        strategy=SimpleNamespace(unwrap_model=lambda chunks: list(chunks)),
    )
    for name in ('_save_task_head_checkpoint', '_load_task_head_checkpoint',
                 '_task_head_state', '_restore_task_head_state', '_attached_head',
                 '_task_head_host', '_task_head_is_master', '_task_head_carries_on_this_rank',
                 '_params_read_scope'):
        setattr(wrapper, name, getattr(MegatronModel, name).__get__(wrapper))
    return wrapper


def test_head_checkpoint_writer_is_the_last_pp_stage(tmp_path, monkeypatch):
    """The head writer is the head-owning (last PP) stage's DP-0/TP-0 member, not global
    rank 0; a rank with no head due to the PP layout must restore without raising."""
    import torch.nn as nn
    import torch.distributed as dist
    from safetensors.torch import load_file

    monkeypatch.setattr(dist, 'is_initialized', lambda: True)

    # Only the last stage's DP-0/TP-0 member writes; the DP test must use the dp-WITH-cp
    # group, or every CP rank would pass a plain dp-rank test and race writers on one file.
    for last, tp, dp_cp, expected in [(True, 0, 0, True), (True, 1, 0, False),
                                      (True, 0, 1, False), (False, 0, 0, False)]:
        monkeypatch.setattr('megatron.core.parallel_state.is_pipeline_last_stage', lambda: last)
        monkeypatch.setattr('megatron.core.parallel_state.get_tensor_model_parallel_rank', lambda: tp)
        # Plain-dp rank stays 0 on every CP rank; the with-cp rank separates them.
        monkeypatch.setattr(
            'megatron.core.parallel_state.get_data_parallel_rank',
            lambda with_context_parallel=False, **kw: (dp_cp if with_context_parallel else 0))
        wrapper = _megatron_head_wrapper(SimpleNamespace())
        assert wrapper._task_head_is_master() is expected, (last, tp, dp_cp)

    # A rank-0-on-first-stage save still lands the file: the last-stage rank exports.
    monkeypatch.setattr('megatron.core.parallel_state.is_pipeline_last_stage', lambda: True)
    monkeypatch.setattr('megatron.core.parallel_state.get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(
        'megatron.core.parallel_state.get_data_parallel_rank',
        lambda with_context_parallel=False, **kw: (0 if with_context_parallel else 0))
    head = nn.Linear(4, 3)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(1.0)
    saved_weights = {k: v.detach().clone() for k, v in head.named_parameters()}
    checkpoint_dir = tmp_path / 'ckpt'
    checkpoint_dir.mkdir()
    last_stage = _megatron_head_wrapper(SimpleNamespace(task_head=head))
    last_stage._save_task_head_checkpoint(str(checkpoint_dir), 'a')
    state = load_file(str(checkpoint_dir / 'task_head.safetensors'))
    assert set(state) == {f'task_head.{k}' for k in saved_weights}
    for key, tensor in state.items():
        torch.testing.assert_close(tensor, saved_weights[key[len('task_head.'):]], rtol=0, atol=0)

    # A first-stage rank has no head BY LAYOUT and must not raise; a no-head rank outside
    # the layout (single process, no PP split) still fails loudly.
    monkeypatch.setattr('megatron.core.parallel_state.is_pipeline_last_stage', lambda: False)
    first_stage = _megatron_head_wrapper(SimpleNamespace())
    first_stage._load_task_head_checkpoint(str(checkpoint_dir), 'a')  # no raise
    assert first_stage._task_head_carries_on_this_rank() is False

    monkeypatch.setattr(dist, 'is_initialized', lambda: False)
    fresh = nn.Linear(4, 3)
    cold = _megatron_head_wrapper(SimpleNamespace(task_head=fresh))
    cold._load_task_head_checkpoint(str(checkpoint_dir), 'a')
    for k, v in fresh.named_parameters():
        torch.testing.assert_close(v.detach(), saved_weights[k], rtol=0, atol=0)

    plain = _megatron_head_wrapper(SimpleNamespace())
    with pytest.raises(ValueError, match='no head to restore'):
        plain._load_task_head_checkpoint(str(checkpoint_dir), 'a')


def test_deployment_default_labels_do_not_leak_to_other_head_tasks(tmp_path, monkeypatch):
    """A reranker tenant reads exactly ONE output row; the seq_cls deployment's default
    num_labels must not leak into it, or the pointwise loss reads the wrong logits."""
    build, _, _, _, _ = _build(tmp_path, monkeypatch, 'seq_cls')
    model = build()  # task='seq_cls', num_labels=3
    from peft import LoraConfig
    model.add_adapter_to_model('r', LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj']),
                               task='reranker')
    model.set_processor('InputProcessor', padding_side='right', adapter_name='r')
    model.set_loss('PointwiseRerankerLoss', adapter_name='r')
    model.set_optimizer('Adam', lr=1e-3, adapter_name='r')
    assert model.task_head_slots.tenant_labels == {'r': 1}
    host = model._task_head_host()
    assert host.task_heads['r'].num_labels == 1
    assert host.task_heads['r'].squeeze_single is False
    # A seq_cls tenant on the same host still defaults to the deployment's 3.
    model.add_adapter_to_model('s', LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj']))
    model.set_optimizer('Adam', lr=1e-3, adapter_name='s')
    assert model.task_head_slots.tenant_labels == {'r': 1, 's': 3}
    assert host.task_heads['s'] is not host.task_heads['r']
    # The optimizer view of a standard tenant maps its leaf to the stable checkpoint name.
    mapping = model._optimizer_param_name_mapping('s', model.optimizer_group['s'].optimizer)
    head_names = [name for name in mapping if name.startswith('task_head_slot_')]
    assert head_names and all(mapping[name] == f'task_head.{name.split("seq_cls.", 1)[1]}' for name in head_names)


def test_slotless_subclass_keeps_the_head_lifecycle_quiet():
    """ms-swift's sentence-transformer host overrides __init__ without super(): tenant
    removal and the head state hooks must not touch the absent slot pool."""
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    assert MultiLoraTransformersModel.task_head_slots is None
    assert MultiLoraTransformersModel._default_head_task is None
    assert MultiLoraTransformersModel._default_num_labels is None
    host = object.__new__(MultiLoraTransformersModel)
    host.multi_adapter = SimpleNamespace(_write_param_tensor=lambda *a: None, _read_param_tensor=lambda t: t)
    host._task_head_host = lambda: SimpleNamespace()
    MultiLoraTransformersModel._release_task_head_slot(host, 'a')  # no raise
    assert MultiLoraTransformersModel._task_head_state(host, 'a') == {}
    MultiLoraTransformersModel._restore_task_head_state(host, 'a', {})  # no raise


def _head_host(monkeypatch, host, build):
    """A TransformersModel shell with the real ``_add_task_head`` bound; ``build`` stands in for the
    worker-side head construction, which needs a real model path and tokenizer."""
    from twinkle import Platform
    from twinkle.model.transformers.transformers import TransformersModel

    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    model = SimpleNamespace(
        model=host, _model_wrapped=False, _build_task_head=build,
        strategy=SimpleNamespace(unwrap_model=lambda inner: inner))
    model._add_task_head = TransformersModel._add_task_head.__get__(model)
    return model


def test_add_task_head_keeps_a_loader_attached_head(monkeypatch):
    """A loader attaches the head and overlays a trained checkpoint before the adapter is added;
    rebuilding over it would drop those weights, so the head must be registered as it is."""
    from torch import nn

    host = nn.Module()
    loader_head = nn.Linear(2, 2)
    with torch.no_grad():
        loader_head.weight.fill_(3.0)
    host.task_head = host.scoring_head = loader_head
    built = []

    def build(task, task_head_loader=None, num_labels=None):
        built.append(task)
        return nn.Linear(2, 2)

    _head_host(monkeypatch, host, build)._add_task_head('a', 'decision', ('family', 'Loader'), None)

    assert built == []
    assert host.task_heads['a'] is loader_head
    assert torch.equal(host.task_head.weight, torch.full((2, 2), 3.0))


def test_add_task_head_attaches_a_fresh_head(monkeypatch):
    """A model with no head of its own gets one built and mounted under both names."""
    from torch import nn

    host, fresh = nn.Module(), nn.Linear(2, 2)
    _head_host(monkeypatch, host, lambda *args, **kwargs: fresh)._add_task_head('a', 'seq_cls', None, 2)

    assert host.task_heads['a'] is fresh
    assert host.task_head is fresh and host.scoring_head is fresh


def test_add_task_head_gives_later_adapters_their_own_head(monkeypatch):
    """Once the dictionary exists every adapter trains its own head, never a shared one."""
    from torch import nn

    host = nn.Module()
    heads = iter([nn.Linear(2, 2), nn.Linear(2, 2)])
    model = _head_host(monkeypatch, host, lambda *args, **kwargs: next(heads))
    model._add_task_head('a', 'seq_cls', None, 2)
    model._add_task_head('b', 'seq_cls', None, 2)

    assert set(host.task_heads) == {'a', 'b'}
    assert host.task_heads['a'] is not host.task_heads['b']


def test_add_task_head_does_not_adopt_a_head_of_another_task(monkeypatch):
    """A head on the model belongs to the task whose loader attached it: without that loader name
    the adapter must build its own instead of scoring through a foreign head."""
    from torch import nn

    host = nn.Module()
    host.task_head = nn.Linear(2, 2)
    fresh = nn.Linear(2, 2)
    _head_host(monkeypatch, host, lambda *args, **kwargs: fresh)._add_task_head('a', 'seq_cls', None, 2)

    assert host.task_heads['a'] is fresh


def test_native_classification_head_covers_every_head_name():
    """The head-name list is the single source for 'does this model build its own head'; a missing
    name (megatron's ``output_layer``) would attach a second head beside the native one."""
    from torch import nn

    from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES, has_native_classification_head

    assert NATIVE_HEAD_MODULE_NAMES == ('score', 'classifier', 'output_layer')
    for name in NATIVE_HEAD_MODULE_NAMES:
        assert has_native_classification_head(SimpleNamespace(**{name: nn.Linear(2, 2)}))
    assert not has_native_classification_head(nn.Module())



def test_split_head_adapter_key_convention():
    """The one save/load key convention: normalized shallow (SeqClsHead) and deep (decision subtree)
    forms lift the whole relative subtree; LoRA pairs on a head-named module stay with the adapter;
    non-head modules_to_save and empty-leaf wrapper keys fail loudly instead of being dropped."""
    import pytest

    from twinkle.model.base import split_head_adapter_key
    from twinkle.model.tasks import HEAD_MODULE_NAMES, NATIVE_HEAD_MODULE_NAMES
    head_names = set(NATIVE_HEAD_MODULE_NAMES) | set(HEAD_MODULE_NAMES)
    lifted = {
        'base_model.model.score.weight': ('score', 'weight'),
        'base_model.model.score.bias': ('score', 'bias'),
        'base_model.model.scoring_head.mlp.weight': ('scoring_head', 'mlp.weight'),
        'base_model.model.scoring_head.sub.linear.bias': ('scoring_head', 'sub.linear.bias'),
        'base_model.model.score.modules_to_save.default.weight': ('score', 'weight'),
        'base_model.model.scoring_head.modules_to_save.default.mlp.weight': ('scoring_head', 'mlp.weight'),
    }
    for key, expected in lifted.items():
        assert split_head_adapter_key(key, head_names) == expected
    passthrough = (
        'base_model.model.score.lora_A.weight',
        'base_model.model.score.lora_B.default.weight',
        'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight',
        'base_model.model.model.norm.weight',
    )
    for key in passthrough:
        assert split_head_adapter_key(key, head_names) is None
    for bad in ('base_model.model.norm.modules_to_save.default.weight',
                'base_model.model.score.modules_to_save.default'):
        with pytest.raises(ValueError):
            split_head_adapter_key(bad, head_names)


def test_decision_head_rides_adapter_modules_to_save_subtree():
    """A decision / custom head (non-SeqClsHead) writes its WHOLE subtree -- params AND non-persistent
    calibration buffers -- under base_model.model.scoring_head.<rel>, registered as ['scoring_head'];
    split_head_adapter_key lifts the same subtree back (save/load one convention)."""
    from torch import nn

    from twinkle.model.base import TrainableModel, split_head_adapter_key
    from twinkle.model.tasks import HEAD_MODULE_NAMES, NATIVE_HEAD_MODULE_NAMES

    head = nn.Linear(4, 3)
    head.register_buffer('verbalizer_ids', torch.arange(3), persistent=False)
    wrapper = SimpleNamespace(_attached_head=lambda name: head, task_head_slots=None)
    head_state = {
        f'task_head.{name}': tensor.detach().clone()
        for name, tensor in list(head.named_parameters()) + list(head.named_buffers())
    }
    extra, names = TrainableModel._task_head_adapter_keys(wrapper, 'a', head_state)
    assert names == ['scoring_head']
    assert set(extra) == {
        'base_model.model.scoring_head.weight',
        'base_model.model.scoring_head.bias',
        'base_model.model.scoring_head.verbalizer_ids',
    }
    head_names = set(NATIVE_HEAD_MODULE_NAMES) | set(HEAD_MODULE_NAMES)
    lifted = {split_head_adapter_key(key, head_names)[1]: value for key, value in extra.items()}
    assert set(lifted) == {'weight', 'bias', 'verbalizer_ids'}
    for rel, value in lifted.items():
        torch.testing.assert_close(value, head_state[f'task_head.{rel}'])


def test_full_model_save_keeps_the_head_in_the_sidecar(tmp_path, monkeypatch):
    """A full fine-tune (adapter_name='') owns the model's own key space: the attached head must ride
    the task_head sidecar, never base_model.model.* adapter keys, which no plain loader can read."""
    from safetensors.torch import load_file

    from tests.server.integration.cs_tasks.task_models import prepare_models, tiny_backbone
    from twinkle import Platform, initialize
    from twinkle.model.state_dict_utils import verify_saved_checkpoint_keys
    from twinkle.model.transformers.transformers import TransformersModel

    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')
    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    initialize(mode='local')
    paths = prepare_models(tiny_backbone(tmp_path / 'source'), tmp_path / 'bases')
    model = TransformersModel(model_id=paths['embedding'], mixed_precision='no', gradient_checkpointing=False,
                              task='seq_cls', num_labels=3)
    assert model._attached_head('') is not None
    saved = model.save('full', output_dir=str(tmp_path))
    state = {}
    for name in sorted(os.listdir(saved)):
        if name.endswith('.safetensors') and name != 'task_head.safetensors':
            state.update(load_file(os.path.join(saved, name)))
    assert state, sorted(os.listdir(saved))
    assert not [key for key in state if key.startswith('base_model.model.')], sorted(state)[:8]
    assert not verify_saved_checkpoint_keys(saved, set(state))
    sidecar = os.path.join(saved, 'task_head.safetensors')
    assert os.path.exists(sidecar), sorted(os.listdir(saved))
    expected = model._task_head_state('')
    written = load_file(sidecar)
    assert set(written) == set(expected), (sorted(written), sorted(expected))
    for key, value in written.items():
        torch.testing.assert_close(value, expected[key].detach().cpu())


class TestNativeHeadSpecCache:
    """config-level caching of native_classification_head_spec (twinkle.model.tasks): the cache key
    must distinguish configs of the same class, and a real tiny config resolves once and is reused."""

    def test_real_tiny_config_resolves_and_is_cached(self, monkeypatch):
        from transformers import LlamaConfig
        import twinkle.model.tasks as tasks
        monkeypatch.setattr(tasks, '_NATIVE_HEAD_SPEC_CACHE', {})
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, vocab_size=32)
        spec = tasks.native_classification_head_spec(config)
        assert spec == {'name': 'score', 'bias': False}
        # Second call hits the cache: identical object, no second model construction.
        assert tasks.native_classification_head_spec(config) is spec
        assert len(tasks._NATIVE_HEAD_SPEC_CACHE) == 1

    def test_unmapped_model_type_returns_none(self, monkeypatch):
        import twinkle.model.tasks as tasks
        monkeypatch.setattr(tasks, '_NATIVE_HEAD_SPEC_CACHE', {})
        assert tasks.native_classification_head_spec(SimpleNamespace(model_type='no_such_family')) is None

    def test_same_class_different_config_does_not_share_cache_entry(self, monkeypatch):
        # The resolver builds a whole seq_cls model; stub it with a config-dependent spec so the
        # case isolates the cache-key logic (the changed path), not the model construction.
        import twinkle.model.tasks as tasks
        from transformers import LlamaConfig
        monkeypatch.setattr(tasks, '_NATIVE_HEAD_SPEC_CACHE', {})
        calls = []

        def fake_resolve(config):
            calls.append(config.num_labels)
            return {'name': 'score', 'bias': config.num_labels == 2}

        monkeypatch.setattr(tasks, '_resolve_native_head_spec', fake_resolve)
        base = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=2, vocab_size=32)
        config_a = LlamaConfig(num_labels=1, **base)
        config_b = LlamaConfig(num_labels=2, **base)
        spec_a = tasks.native_classification_head_spec(config_a)
        spec_b = tasks.native_classification_head_spec(config_b)
        assert spec_a == {'name': 'score', 'bias': False}
        assert spec_b == {'name': 'score', 'bias': True}
        assert calls == [1, 2]  # resolved separately, not served from a type-only key
        # Re-requesting config_a is cached (no third resolution).
        assert tasks.native_classification_head_spec(config_a) is spec_a
        assert calls == [1, 2]

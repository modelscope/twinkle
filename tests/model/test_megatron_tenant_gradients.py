import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from twinkle import Platform
from twinkle.model.megatron.megatron import MegatronOptimizerGroup
from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel
from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
from twinkle.processor import InputProcessor
from twinkle.utils.trainer_state import dump_trainer_state


def test_megatron_optimizer_groups_reuse_the_replica_data_parallel_group(monkeypatch):
    data_parallel_group = object()
    get_group = Mock(return_value=data_parallel_group)
    mpu = SimpleNamespace(get_data_parallel_group=get_group)
    monkeypatch.setitem(sys.modules, 'megatron.core', SimpleNamespace(mpu=mpu))
    mesh = SimpleNamespace(data_world_size=2, create_process_group=Mock())

    for _ in range(2):
        group = MegatronOptimizerGroup(_device_mesh=mesh)
        assert group._dp_group is data_parallel_group
        assert all(metric.process_group is data_parallel_group
                   for status in (group.train_status, group.eval_status) for metric in status.metrics)

    assert get_group.call_count == 2
    get_group.assert_called_with(with_context_parallel=False)
    mesh.create_process_group.assert_not_called()


@pytest.fixture
def shared_model():
    chunk = nn.Module()
    chunk.proj = nn.Module()
    chunk.proj.lora_A = nn.ModuleDict({name: nn.Linear(1, 1, bias=False) for name in ('left', 'right')})
    for param in chunk.parameters():
        param.main_grad = torch.zeros_like(param)
    model = MultiLoraMegatronModel.__new__(MultiLoraMegatronModel)
    nn.Module.__init__(model)
    model.model = [chunk]
    model.optimizer_group = {name: BaseOptimizerGroup() for name in ('left', 'right')}
    model.task_head_slots = None
    model.multi_adapter = SimpleNamespace(find_lora_by_tenant=lambda name: SimpleNamespace(adapter_name=name))
    model._tenant_grads = {}
    model._fused_log_probs = False
    return model, chunk.proj.lora_A['left'].weight, chunk.proj.lora_A['right'].weight


@pytest.mark.parametrize('resume_only_model', [True, False], ids=['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('interrupted', [False, True], ids=['pending', 'interrupted'])
def test_resume_discards_only_the_target_tenants_backward(
        shared_model, tmp_path, monkeypatch, resume_only_model, interrupted):
    model, left, right = shared_model
    for tenant, param, value in [('right', right, 7.), ('left', left, 3.)]:
        with model._stashed_gradients(tenant):
            param.main_grad.fill_(value)
        group = model.optimizer_group[tenant]
        group.prepare_backward_transaction(finalize_gradients=False, loss_weight=1.)
        group.record_transaction_loss(value, finalize_gradients=False)

    target = model.optimizer_group['left']
    if interrupted:
        target.prepare_backward_transaction(finalize_gradients=True, loss_weight=1.)
    if not resume_only_model:
        dump_trainer_state({
            'cur_step': 8, 'consumed_train_samples': 16, 'gradient_accumulation_steps': 1,
        }, str(tmp_path / 'trainer_state.json'))

    bridge = SimpleNamespace(
        load_weights=lambda *args, **kwargs: None,
        _convert_post_process=lambda *args: None,
        _peft_format=False,
        hf_score_key='score.weight',
        config=SimpleNamespace(task_type='causal_lm'))
    model.strategy = SimpleNamespace(bridge=bridge, unwrap_model=lambda chunks: chunks)
    model.multi_adapter.save_context = lambda name: nullcontext(name)
    model.multi_adapter.hf_lora_key_context = lambda name: nullcontext()
    model.multi_adapter.load_lora_converter = None
    monkeypatch.setattr(model, '_load_task_head_checkpoint', lambda *args: None)
    monkeypatch.setattr(model, '_load_multi_lora_optimizer', lambda *args, **kwargs: None)

    restored = model.resume_from_checkpoint(str(tmp_path), resume_only_model=resume_only_model, adapter_name='left')
    assert restored['cur_step'] == (0 if resume_only_model else 8)
    with model._stashed_gradients('left'):
        assert left.main_grad.item() == 0.
    target.require_finalized('step the optimizer')
    assert not target.prepare_backward_transaction(finalize_gradients=True, loss_weight=1.)
    assert target.record_transaction_loss(4., finalize_gradients=True) == 4.

    with model._stashed_gradients('right'):
        assert right.main_grad.item() == 7.
    peer = model.optimizer_group['right']
    assert peer.prepare_backward_transaction(finalize_gradients=True, loss_weight=1.)
    assert peer.record_transaction_loss(2., finalize_gradients=True) == 9.


def test_save_with_optimizer_rejects_unfinished_backward_before_writing(shared_model, tmp_path):
    model, _, _ = shared_model
    model.optimizer_group['left'].prepare_backward_transaction(finalize_gradients=False, loss_weight=1.)
    model.optimizer_group['left'].record_transaction_loss(1., finalize_gradients=False)

    with pytest.raises(RuntimeError, match='Cannot save training state while a deferred backward is pending'):
        model.save('step', str(tmp_path), adapter_name='left', save_optimizer=True)

    assert not list(tmp_path.iterdir())


@pytest.fixture
def schedule_model(shared_model, monkeypatch):
    model, left, right = shared_model
    model.active_group = None
    model.multi_adapter.adapter = lambda name: nullcontext()
    model.model[0].config = SimpleNamespace()
    model.variable_seq_lengths = True
    model.device_mesh = SimpleNamespace(world_size=2, cp_world_size=1, vpp_size=1,
                                        _get_dp_fsdp_world_size=lambda: 1)
    model._router_replay_enabled = False
    model._mtp = SimpleNamespace(note_num_microbatches=Mock())
    monkeypatch.setattr(model, '_mtp_training_enabled', lambda **kwargs: False)
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    model.strategy = SimpleNamespace(
        unwrap_model=lambda chunks: chunks,
        transactional_grad_schedule=lambda *args, **kwargs: nullcontext(),
        uses_fsdp=lambda config: False,
        ddp_config={},
    )
    inputs = [{'input_ids': [1], 'labels': [1]}]
    group = model.optimizer_group['left']
    group.train_status = TrainStatus()
    group.eval_status = TrainStatus()
    group.loss_instance = Mock(batch_normalizer=Mock(return_value=1))
    group.processor = Mock(spec=InputProcessor, return_value=[{'input_ids': torch.tensor([[1]])}])
    group.processor.unpack_inputs.return_value = inputs
    schedule = Mock(return_value=[])
    pp = SimpleNamespace(get_forward_backward_func=lambda: schedule)
    mpu = SimpleNamespace(get_pipeline_model_parallel_world_size=lambda: 1,
                          get_data_parallel_group=lambda **kwargs: SimpleNamespace(size=lambda: 1))
    monkeypatch.setitem(sys.modules, 'megatron.core', SimpleNamespace(parallel_state=mpu))
    monkeypatch.setitem(sys.modules, 'megatron.core.pipeline_parallel', pp)
    return model, left, right, inputs, schedule


@pytest.fixture
def training_scope_failures(schedule_model, monkeypatch):
    model, *_ = schedule_model
    failures = []

    @contextmanager
    def observe(operation=None):
        try:
            yield
        except Exception as exc:
            failures.append((operation, exc))
            raise

    monkeypatch.setattr(model, '_distributed_training_scope', observe)
    return failures


@pytest.mark.parametrize('finalize_gradients', [True, False], ids=['ordinary', 'deferred'])
def test_failed_backward_discards_partial_gradients_and_blocks_training(
        schedule_model, tmp_path, finalize_gradients):
    model, left, right, inputs, schedule = schedule_model
    group = model.optimizer_group['left']
    group.optimizer = Mock()
    with model._stashed_gradients('left'):
        left.main_grad.fill_(3.)
    with model._stashed_gradients('right'):
        right.main_grad.fill_(7.)

    failure = RuntimeError('injected backward failure')

    def partial_backward(**kwargs):
        left.main_grad.add_(5.)
        raise failure

    schedule.side_effect = partial_backward
    with pytest.raises(RuntimeError, match='injected backward failure') as error:
        model.forward_backward(inputs=inputs, adapter_name='left', finalize_gradients=finalize_gradients)
    assert error.value is failure

    assert left.main_grad.item() == 0.
    with model._stashed_gradients('left'):
        assert left.main_grad.item() == 3.
    with model._stashed_gradients('right'):
        assert right.main_grad.item() == 7.

    with pytest.raises(RuntimeError, match='Cannot step the optimizer.*backward.*interrupted'):
        model.step(adapter_name='left')
    group.optimizer.step.assert_not_called()
    with pytest.raises(RuntimeError, match='Cannot save training state.*backward.*interrupted'):
        model.save('step', str(tmp_path), adapter_name='left', save_optimizer=True)
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match='backward.*interrupted'):
        model.forward_backward(inputs=inputs, adapter_name='left')
    schedule.assert_called_once()


def test_backward_validation_error_allows_retry(schedule_model):
    model, left, _, inputs, schedule = schedule_model
    with pytest.raises(ValueError, match='inputs empty'):
        model.forward_backward(inputs=[], adapter_name='left')
    schedule.assert_not_called()

    def successful_backward(**kwargs):
        left.main_grad.add_(2.)
        return []

    schedule.side_effect = successful_backward
    for _ in range(2):
        model.forward_backward(inputs=inputs, adapter_name='left')
    model.optimizer_group['left'].require_finalized('step the optimizer')
    with model._stashed_gradients('left'):
        assert left.main_grad.item() == 4.


@pytest.mark.parametrize('forward_only', [False, True], ids=['training', 'forward-only'])
def test_pipeline_result_packing_failure(schedule_model, training_scope_failures, monkeypatch, forward_only):
    model, left, _, inputs, schedule = schedule_model
    mpu = sys.modules['megatron.core'].parallel_state
    mpu.get_pipeline_model_parallel_world_size = lambda: 2
    mpu.get_pipeline_model_parallel_last_rank = lambda: 1
    mpu.get_pipeline_model_parallel_group = object
    failure = torch.OutOfMemoryError('injected failure packing pipeline results')
    broadcast = Mock()

    def fail_packing(tensors):
        schedule.assert_called_once()
        assert len(tensors) == 2 and all(tensor.ndim == 0 for tensor in tensors)
        raise failure

    monkeypatch.setattr(torch, 'stack', fail_packing)
    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    with pytest.raises(torch.OutOfMemoryError, match='injected failure packing pipeline results') as error:
        model.forward_backward(inputs=inputs, adapter_name='left', forward_only=forward_only)

    assert error.value is failure
    # Eval runs the same PP collectives, so a failure there can leave other ranks blocked too: the
    # distributed scope covers forward_only as well. Only the gradient transaction is training-only.
    assert training_scope_failures == [(None, failure)]
    assert model.optimizer_group['left'].pending_failed == (not forward_only)
    assert left.main_grad.item() == 0.
    broadcast.assert_not_called()


def test_gradient_writeback_failure_blocks_tenant_training(schedule_model, training_scope_failures, monkeypatch):
    model, left, _, inputs, schedule = schedule_model
    group = model.optimizer_group['left']
    group.optimizer = Mock()
    original_clone = torch.Tensor.clone
    failure = torch.OutOfMemoryError('injected gradient allocation failure')

    def successful_backward(**kwargs):
        left.main_grad.fill_(2.)
        return []

    def clone(tensor, *args, **kwargs):
        if tensor.data_ptr() == left.main_grad.data_ptr():
            assert tensor.item() == 2.
            raise failure
        return original_clone(tensor, *args, **kwargs)

    schedule.side_effect = successful_backward
    monkeypatch.setattr(torch.Tensor, 'clone', clone)
    with pytest.raises(torch.OutOfMemoryError, match='injected gradient allocation failure') as error:
        model.forward_backward(inputs=inputs, adapter_name='left')

    assert error.value is failure
    assert training_scope_failures == [('stash tenant gradients', failure)]
    assert left.main_grad.item() == 0.
    assert group.pending_failed
    with pytest.raises(RuntimeError, match='Cannot step the optimizer.*backward.*interrupted'):
        model.step(adapter_name='left')
    group.optimizer.step.assert_not_called()


def test_forward_only_does_not_touch_tenant_gradients(schedule_model, monkeypatch):
    model, left, _, inputs, schedule = schedule_model
    group = model.optimizer_group['left']
    with model._stashed_gradients('left'):
        left.main_grad.fill_(3.)
    stash = model._tenant_grads['left'][left]
    monkeypatch.setattr(model.multi_adapter, 'adapter', lambda name, **kwargs: nullcontext())
    monkeypatch.setattr(model, '_lazy_wrap_model', Mock())
    monkeypatch.setattr(model, '_stashed_gradients', Mock(side_effect=AssertionError('unexpected gradient I/O')))

    model.forward_only(inputs=inputs, adapter_name='left')

    assert schedule.call_args.kwargs['forward_only']
    assert stash.item() == 3.
    assert left.main_grad.item() == 0.
    assert not group.pending_failed


@pytest.mark.parametrize('world_size, forward_only', [(1, False), (2, True)], ids=['single-rank', 'forward-only'])
def test_other_schedule_failures_keep_the_original_error(schedule_model, world_size, forward_only):
    model, _, _, inputs, schedule = schedule_model
    model.device_mesh.world_size = world_size
    failure = ValueError('injected schedule failure')
    schedule.side_effect = failure

    with pytest.raises(ValueError) as error:
        model.forward_backward(inputs=inputs, adapter_name='left', forward_only=forward_only)
    assert error.value is failure
    assert model.optimizer_group['left'].pending_failed == (not forward_only)

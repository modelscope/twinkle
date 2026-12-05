from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel
from twinkle.model.optimizer_group import BaseOptimizerGroup
from twinkle.utils.trainer_state import dump_trainer_state


@pytest.fixture
def shared_model():
    class SharedChunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Module()
            self.proj.lora_A = nn.ModuleDict({name: nn.Linear(1, 1, bias=False) for name in ('left', 'right')})
            for param in self.parameters():
                param.main_grad = torch.zeros_like(param)
                param.grad_added_to_main_grad = False

        def zero_grad_buffer(self):
            for param in self.parameters():
                param.main_grad.zero_()
                param.grad_added_to_main_grad = False

    chunk = SharedChunk()
    model = MultiLoraMegatronModel.__new__(MultiLoraMegatronModel)
    nn.Module.__init__(model)
    model.model = [chunk]
    model.optimizer_group = {name: BaseOptimizerGroup() for name in ('left', 'right')}
    model.task_head_slots = None
    model.multi_adapter = SimpleNamespace(find_lora_by_tenant=lambda name: SimpleNamespace(adapter_name=name))
    model._shared_grad_chunks = (chunk,)
    model._gradient_tenant = None
    model._gradient_pending = False
    model._parked_gradients = {}
    return model, chunk.proj.lora_A['left'].weight, chunk.proj.lora_A['right'].weight


def test_interleaved_tenants_keep_their_gradients_across_a_peer_step(shared_model):
    model, left, right = shared_model
    model._select_gradient_tenant('right')
    right.main_grad.fill_(7)
    right.grad_added_to_main_grad = True
    model._gradient_pending = True

    model._select_gradient_tenant('left')
    assert right.main_grad.item() == 0
    left.main_grad.fill_(3)
    model._gradient_pending = True
    model._discard_tenant_gradients('left')

    model._select_gradient_tenant('right')
    assert right.main_grad.item() == 7
    assert right.grad_added_to_main_grad
    assert left.main_grad.item() == 0

    model._select_gradient_tenant('left')
    model._discard_tenant_gradients('right')
    model._select_gradient_tenant('right')
    assert right.main_grad.item() == 0
    assert not model._parked_gradients


def test_forward_only_leaves_a_peers_pending_gradients_in_place(monkeypatch):
    model = MultiLoraMegatronModel.__new__(MultiLoraMegatronModel)
    nn.Module.__init__(model)
    model.optimizer_group = {'right': object()}
    model.multi_adapter = SimpleNamespace(adapter=lambda name: nullcontext())
    model._gradient_tenant = 'left'
    model._gradient_pending = True
    monkeypatch.setattr(MegatronModel, 'forward_backward', lambda self, **kwargs: 'output')

    assert model.forward_backward(inputs=[], adapter_name='right', forward_only=True) == 'output'
    assert model._gradient_tenant == 'left'
    assert model._gradient_pending


@pytest.mark.parametrize('resume_only_model', [True, False], ids=['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('interrupted', [False, True], ids=['pending', 'interrupted'])
def test_resume_discards_only_the_target_tenants_backward(
        shared_model, tmp_path, monkeypatch, resume_only_model, interrupted):
    model, left, right = shared_model
    for tenant, param, value in [('right', right, 7.), ('left', left, 3.)]:
        model._select_gradient_tenant(tenant)
        param.main_grad.fill_(value)
        param.grad_added_to_main_grad = True
        model._gradient_pending = True
        group = model.optimizer_group[tenant]
        group.prepare_backward_transaction(finalize_gradients=False, loss_weight=1.)
        group.record_transaction_loss(value, finalize_gradients=False)

    target = model.optimizer_group['left']
    if interrupted:
        target.prepare_backward_transaction(finalize_gradients=True, loss_weight=1.)
    if not resume_only_model:
        # Restore left while right owns the active buffer, so left's gradient is parked.
        model._select_gradient_tenant('right')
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
    model._select_gradient_tenant('left')
    assert left.main_grad.item() == 0.
    assert not left.grad_added_to_main_grad
    target.require_finalized('step the optimizer')
    assert not target.prepare_backward_transaction(finalize_gradients=True, loss_weight=1.)
    assert target.record_transaction_loss(4., finalize_gradients=True) == 4.

    model._select_gradient_tenant('right')
    assert right.main_grad.item() == 7.
    assert right.grad_added_to_main_grad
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


def test_failed_backward_keeps_ownership_of_partially_written_gradients(shared_model, monkeypatch):
    model, left, _ = shared_model
    model.multi_adapter.adapter = lambda name: nullcontext()

    def partial_backward(self, **kwargs):
        left.main_grad.fill_(3.)
        raise RuntimeError('injected backward failure')

    monkeypatch.setattr(MegatronModel, 'forward_backward', partial_backward)
    with pytest.raises(RuntimeError, match='injected backward failure'):
        model.forward_backward(inputs=[], adapter_name='left', finalize_gradients=False)

    model._discard_tenant_gradients('left')
    assert left.main_grad.item() == 0.

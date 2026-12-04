from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn

from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel


def test_interleaved_tenants_keep_their_gradients_across_a_peer_step():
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
    left = chunk.proj.lora_A['left'].weight
    right = chunk.proj.lora_A['right'].weight
    model = MultiLoraMegatronModel.__new__(MultiLoraMegatronModel)
    nn.Module.__init__(model)
    model.model = [chunk]
    model.task_head_slots = None
    model.multi_adapter = SimpleNamespace(find_lora_by_tenant=lambda name: SimpleNamespace(adapter_name=name))
    model._shared_grad_chunks = (chunk,)
    model._gradient_tenant = None
    model._gradient_pending = False
    model._parked_gradients = {}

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

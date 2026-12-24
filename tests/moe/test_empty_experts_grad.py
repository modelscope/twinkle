import torch
from torch import nn

from twinkle.kernel.ops import preserve_empty_experts_grad
from twinkle.model.transformers.strategy.native_fsdp import _register_empty_experts_grad_hook


class _TinyExperts(nn.Module):

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.frozen = nn.Parameter(torch.ones(2, 2), requires_grad=False)

    def forward(self, x):
        if x.numel() == 0:
            return x
        return self.proj(x)


def test_preserve_empty_experts_grad_emits_zero_grads():
    module = _TinyExperts()
    output = preserve_empty_experts_grad(torch.empty(0, 4), module)

    assert output.shape == (0, 4)
    assert output.requires_grad
    output.sum().backward()

    for param in (module.proj.weight, module.proj.bias):
        assert param.grad is not None
        assert param.grad.shape == param.shape
        assert torch.count_nonzero(param.grad) == 0
    assert module.frozen.grad is None


def test_preserve_empty_experts_grad_skips_no_grad():
    module = _TinyExperts()
    output = torch.empty(0, 4)
    with torch.no_grad():
        result = preserve_empty_experts_grad(output, module)
    assert result is output
    assert not result.requires_grad


def test_empty_experts_grad_hook_wraps_empty_forward():
    module = _TinyExperts()
    _register_empty_experts_grad_hook(module)
    _register_empty_experts_grad_hook(module)

    output = module(torch.empty(0, 4))
    assert output.shape == (0, 4)
    assert output.requires_grad
    output.sum().backward()

    assert module.proj.weight.grad is not None
    assert torch.count_nonzero(module.proj.weight.grad) == 0
    assert module.proj.bias.grad is not None
    assert torch.count_nonzero(module.proj.bias.grad) == 0

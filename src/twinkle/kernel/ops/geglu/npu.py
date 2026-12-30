# Copyright (c) ModelScope Contributors. All rights reserved.
"""在昇腾上训练采用右侧填充的 Gemma 3 时，仅保存有效位置的 GeGLU 激活值。

只需调用一次 kernelize，之后为每个微批次传入各序列的完整有效长度。

用法示例::

    from twinkle.kernel import KernelChoice, kernelize
    from twinkle.kernel.ops.geglu.npu import right_padded_batch

    target = 'transformers.models.gemma3.modeling_gemma3.Gemma3MLP.forward'
    kernelize(model, {target: KernelChoice(op='geglu', backends=('npu',))})
    with right_padded_batch(lengths, input_ids.size(1), input_ids.device):
        model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.backward()

紧凑存储模式仅支持一阶梯度。在 right_padded_batch 上下文之外，
前向计算沿用模型原有的激活函数和乘法。
"""
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from contextvars import ContextVar
from operator import index
from torch.autograd.function import once_differentiable

_batch = ContextVar('geglu_right_padded_batch', default=None)


@contextmanager
def right_padded_batch(lengths, width, device, *, check_padding_grad=False):
    """用主机端的有效长度和填充后的序列宽度设置当前微批次的上下文。

    每个长度都要计入完整的有效前缀，包括提示词中的所有 token。
    仅当所有被省略的填充位置在 MLP 输出处的上游梯度均为零时，才能使用此优化。
    启用 check_padding_grad 可在反向传播时检查这一条件，但会触发设备同步。
    使用激活检查点时，需保持此上下文直到反向传播结束。
    """
    lengths = tuple(index(n) for n in lengths)
    width = index(width)
    if not lengths or width <= 0 or any(n < 0 or n > width for n in lengths):
        raise ValueError('Invalid right-padded batch lengths')

    rows = None
    if sum(lengths) < len(lengths) * width:
        indices = [i * width + j for i, n in enumerate(lengths) for j in range(n)]
        rows = torch.tensor(indices, dtype=torch.long, device=device)
    token = _batch.set((lengths, width, rows, check_padding_grad))
    try:
        yield
    finally:
        _batch.reset(token)


class _CompactGeGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, gate, up, rows, check_lengths):
        activation = F.gelu(gate, approximate='tanh')

        def select(tensor):
            return tensor.flatten(0, 1).index_select(0, rows)

        need_gate, need_up = ctx.needs_input_grad[:2]
        ctx.save_for_backward(
            select(gate) if need_gate else None,
            select(up) if need_gate else None,
            select(activation) if need_up else None,
            rows,
        )
        ctx.check_lengths = check_lengths
        # index_select 已复制反向传播所需的行，因此可以原地将乘积写入 activation。
        return activation.mul_(up)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up, activation, rows = ctx.saved_tensors
        for i, length in enumerate(ctx.check_lengths):
            if length < grad.size(1) and torch.count_nonzero(grad[i, length:]).item():
                raise RuntimeError('Nonzero GeGLU gradient on right padding')
        valid_grad = grad.flatten(0, 1).index_select(0, rows)

        def restore(values):
            dense = grad.new_zeros(grad.shape)
            dense.flatten(0, 1).index_copy_(0, rows, values)
            return dense

        dgate = dup = None
        if gate is not None:
            dgate = restore(torch.ops.aten.gelu_backward.default(valid_grad * up, gate, approximate='tanh'))
        if activation is not None:
            dup = restore(valid_grad * activation)
        return dgate, dup, None, None


def npu_geglu_forward(self, x):
    """替换 Gemma 3 MLP 的前向计算，仅在 right_padded_batch 上下文中启用紧凑存储。"""
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    batch = _batch.get()
    if (batch is None or not torch.is_grad_enabled() or gate.dtype not in (torch.float32, torch.bfloat16)
            or gate.dtype != up.dtype or self.config.hidden_activation != 'gelu_pytorch_tanh'):
        return self.down_proj(self.act_fn(gate) * up)

    lengths, width, rows, check = batch
    if gate.ndim != 3 or gate.shape[:2] != (len(lengths), width):
        raise ValueError('GeGLU input shape does not match right_padded_batch')
    if rows is None or rows.numel() == 0:
        product = self.act_fn(gate) * up
    else:
        if rows.device != gate.device:
            raise ValueError('GeGLU input and right_padded_batch must be on the same device')
        product = _CompactGeGLU.apply(gate, up, rows, lengths if check else ())
    return self.down_proj(product)

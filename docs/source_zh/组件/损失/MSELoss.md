# MSE 损失

`MSELoss` 对 `outputs['logits']` 与 `inputs['labels']` 逐元素做均方误差，用于回归式任务（数值目标）。它声明 `require_logits=True`，microbatch 损失按样本数占比缩放。

```python
from twinkle.loss import MSELoss

model.set_loss(MSELoss)
```

没有构造参数；`torch.nn.MSELoss()` 默认对所有元素取平均，不处理 `ignore_index`，`labels` 须与 `logits` 同形状。

> 序列分类任务的回归目标用 `SeqClsLoss(problem_type='regression')`，它按 HF 的头与数值约定处理。

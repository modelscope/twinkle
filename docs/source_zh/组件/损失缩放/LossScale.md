# 损失缩放

损失缩放是编码后 batch 中与 `labels` 逐 token 对齐的权重字段 `loss_scale`：每个 token 的损失先乘以对应的权重，再按 mask 求和与归一化。它用于在同一序列内给不同 token 不同的损失权重，例如工具轨迹中只训练模型生成的动作与回复，或对某些片段降权。

```python
from twinkle.loss import CrossEntropyLoss

loss = CrossEntropyLoss()
out = loss(inputs, outputs)                    # LossOutput(loss, num_tokens)
labels, per_token, mask = loss.get_per_token_loss(inputs, outputs)  # 逐 token 损失，已乘 loss_scale

# inputs['loss_scale'] 的元素数必须与 labels 一致，否则报错
```

`loss_scale` 由模板在编码阶段写入 `InputFeature`，每个 token 一个浮点数；不写入时 loss 不做缩放。以 `CrossEntropyLoss` 为例，逐 token 损失的计算顺序是：取 `logps`，按 `label_smoothing`、`dft`、`probability_weight` 调整，乘 `loss_scale`，最后按 `ignore_index` 生成 mask 并归约。

- `reduction='sum'`：返回 `(per_token * mask).sum()` 与有效 token 数 `num_tokens`，由训练侧跨 micro-batch 累积后按总 token 数归一化。
- 其他 reduction：返回按本 batch 有效 token 数归一化后的均值损失，`num_tokens=0`。

自定义 loss 若需要同样的逐 token 加权，照此读取 `inputs.get('loss_scale')` 并 `reshape_as` 到逐 token 损失上即可。

> LossScale 在模型训练流水线中内部使用。使用 `model.forward_backward()` 时会自动应用。

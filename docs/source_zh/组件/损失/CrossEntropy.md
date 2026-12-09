# 交叉熵

`CrossEntropyLoss` 是 SFT 与预训练的默认损失：在每个监督位置取目标 token 的 log 概率，取负后按 token 平均或求和。

```python
from twinkle.loss import CrossEntropyLoss

model.set_loss(CrossEntropyLoss, reduction='sum', label_smoothing=0.0)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `ignore_index` | 不计分的 label，默认 -100 |
| `reduction` | `'mean'`（默认）按有效 token 平均，`num_tokens=0`；`'sum'` 对有效 token 求和并返回 `num_tokens`，由模型按全局 token 数归一化成逐 token 平均 |
| `dft` | 开启 DFT 加权（arxiv 2508.05629）：逐 token 损失乘以当前概率 p（detach），即 `-p·log p` |
| `probability_weight` | `None` 或 `'p_one_minus_p'`：逐 token 损失乘以 `p(1-p)`，强调模型不确定的位置 |
| `label_smoothing` | 与 `F.cross_entropy` 的同名参数一致，混入均匀分布项；需要整词表分布，所以开启后 `require_logits=True` |

## 计算

forward 默认只产出 `outputs['logps']`（目标 token 的 log 概率，不物化整词表），损失直接用它；`label_smoothing` 开启时改用 `outputs['logits']` 自己做 `log_softmax`。若 forward 已经只给了预 gather 的 logps 却开了 `label_smoothing`，报错。

`labels == ignore_index` 的位置不计入分母。`inputs['loss_scale']` 存在时（与 `labels` 对齐的逐 token 权重，见 [损失缩放](../损失缩放/LossScale.md)）乘到逐 token 损失上，元素数不符报错。`ChannelLoss` 在此基础上额外按 `inputs['channel']` 输出分组的 `[loss_sum, token_count]`，目标不变。

> 模型默认挂的就是 `CrossEntropyLoss(reduction='sum')`：梯度累积时按全局 token 数归一化，各 microbatch 的 token 数不同也不改变结果。大词表模型显存吃紧时用 `ChunkedCrossEntropyLoss`（沿 token 维分块）或 `LigerFusedLinearCrossEntropyLoss`（融合 lm_head）。

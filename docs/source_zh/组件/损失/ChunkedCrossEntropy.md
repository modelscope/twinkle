# 分块交叉熵

`ChunkedCrossEntropyLoss` 与 `CrossEntropyLoss` 数值完全相同，只是把 `[token 数, 词表]` 的 `log_softmax` 沿 token 维分块计算，每次只物化一块概率张量，用于大词表模型因整块 logits 的 softmax 中间量而显存不足的场景。

```python
from twinkle.loss import ChunkedCrossEntropyLoss

model.set_loss(ChunkedCrossEntropyLoss, chunk_size=1024, reduction='sum')
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `chunk_size` | 每块处理的 token（logits 的行）数，必须为正；只影响显存与吞吐，不影响结果 |
| `ignore_index` | 不计分的 label，默认 -100 |
| `reduction` | `'mean'`（默认）或 `'sum'`，语义同 `CrossEntropyLoss`；不支持 `'none'` |
| `dft` | 开启 DFT 加权 `-p·log p`，权重 detach |

`chunk_size` 必须显式传入，没有默认值。

## 计算

它声明 `require_logits=True`、`require_logps=False`：需要完整 logits 自己分块，不要上游预先 gather logps（那一步已经付出了想省掉的整词表 softmax 显存）。计算放在自定义 `autograd.Function` 里：forward 按块累加损失（fp32 累加，避免 bf16 下大量 token 求和丢精度），backward 新分配一块 `grad_logits` 写梯度，输入的 `logits` 不被修改。`ctx.save_for_backward` 让保存的张量随计算图释放，`retain_graph=True` 的二次 backward 仍可用。

若 `outputs['logps']` 已经存在，分块没有意义，退化为 `CrossEntropyLoss` 的同一公式。

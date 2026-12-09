# 分块线性交叉熵

`ChunkedLinearCrossEntropyLoss` 用于带标准线性输出头（`lm_head`）的 Transformers 因果语言模型。与 [分块交叉熵](ChunkedCrossEntropy.md) 只对已生成的 logits 分块计算不同，它把输出头的线性投影也沿 token 维分块，避免为整批 token 一次性生成完整的词表 logits。

```python
from twinkle.loss import ChunkedLinearCrossEntropyLoss

model.set_loss(ChunkedLinearCrossEntropyLoss, chunk_size=1024, reduction='sum')
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `chunk_size` | 每块最多投影的 token 数，默认 `1024`，必须为正整数；减小它可降低显存占用，但会增加投影次数 |
| `ignore_index` | 除 `-100` 外额外忽略的标签 ID，默认 `-100` |
| `reduction` | `'sum'`（默认）返回损失总和与有效 token 数供训练归一化；`'mean'` 按有效 token 数求平均 |
| `label_smoothing` | 标签平滑系数，默认 `0.0`，范围为 `[0, 1]` |
| `softcap` | 对进入交叉熵的 logits 应用 tanh 限幅，默认 `None`；启用时须为正数，模型已限幅时不要重复设置 |
| `skip_ignored_tokens` | 融合路径是否跳过被忽略 token 的投影，默认 `True` |

不支持 `dft`。`loss_scale` 可为每个 token 的损失加权，但不改变平均损失的分母。

## 计算

它声明 `require_logits=True`、`require_logps=False` 和 `fused_lm_head=True`。融合路径把隐藏状态和输出头交给损失函数：前向按块投影并累加损失，反向重新计算每块的 logits。输出头可训练时仍需完整的权重梯度累加器；冻结时不需要。序列并行在融合路径下聚合的是隐藏状态，不是词表 logits；由于没有完整 logits，`Accuracy` 不累计。

当调用方请求 `logits`、`logps`、`entropies`、`values`，或启用采样重放时，模型走普通前向并生成完整 logits，损失函数直接用这些 logits 计算交叉熵，不再节省投影显存。

融合路径只适用于输出头之后不再变换 logits 的模型。如果模型的 `config` 或 `text_config` 中 `final_logit_softcapping`、`logits_scaling` 或 `logit_scale` 有非 `None` 且不等于 `1` 的值，进入融合路径时会抛出 `ValueError`。这类模型请改用 `CrossEntropyLoss`。融合路径仅支持一阶梯度，不适用于直接在输出头上应用 LoRA 或自定义输出头计算，也不支持可训练的 ZeRO-3 输出头。

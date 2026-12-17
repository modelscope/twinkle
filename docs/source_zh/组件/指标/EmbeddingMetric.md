# EmbeddingMetric

`EmbeddingMetric` 统计对比学习（`InfonceLoss`）训练中的嵌入质量：锚点与正样本的余弦相似度，以及锚点与批内其他正样本的相似度。

```python
from twinkle.metric import EmbeddingMetric

model.set_loss('InfonceLoss')
model.add_metric(EmbeddingMetric, is_training=True)
```

## 数据布局

它沿用 `InfonceLoss` 的样本布局：batch 中 `labels` 非零的行是锚点，紧跟其后的下一行是它的正样本。`outputs['embeddings']`（没有则 `outputs['logits']`）是句向量，三维时取第一个位置。

多卡时先在 `process_group` 上 `all_gather` 各 rank 的向量与 `labels`（按最大行数 padding 后裁回），使锚点能与整个全局 batch 的正样本比较，与 loss 的全局负样本范围一致。

## 输出

| 键 | 含义 |
|---|---|
| `pos_sim` | 锚点与正样本的平均余弦相似度 |
| `pos_sim_min` / `pos_sim_max` | 累计窗口内的最小 / 最大值 |
| `neg_sim` | 锚点与其他样本的正样本的平均点积相似度，全局 batch 只有一对时不输出 |
| `loss` | `outputs['loss']` 按 microbatch 平均 |
| `grad_norm` | 训练循环透传的最近一次梯度范数 |

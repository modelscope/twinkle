# 嵌入损失变体

句向量训练损失都继承 `EmbeddingLoss`，输入是 `outputs['embeddings']`（没有则 `outputs['logits']`，三维时取第一个位置做池化）。批内负样本与跨 rank 聚合的主损失是 [InfoNCE 损失](InfoNCELoss.md)。

## Matryoshka（MRL）

`mrl_dims` 是 `{维度: 权重}`：同时训练嵌入的若干嵌套前缀，损失按前缀分别计算后加权求和，一个 checkpoint 在 serving 时可截到较小维度。不传或为空则走普通单遍路径。`CosineSimilarityLoss` 不支持 MRL（回归目标是绝对相似度，截断前缀不保持它），传入会报错。

## CosineSimilarityLoss

把句对的余弦相似度回归到连续标签。嵌入按 `[s1_0, s2_0, s1_1, s2_1, ...]` 交错排列，`inputs['labels']` 每对一个分数（`B/2` 个，不是 `B` 个）。

## ContrastiveLoss

相似对拉近、不相似对推远到 margin 之外。`inputs['labels']` 每对一个二元标记（1 = 相似）；不相似对只在距离仍小于 `margin` 时贡献损失（hinge），避免把负样本无限推远。

| 参数 | 含义 |
|---|---|
| `margin` | 不相似对的距离须超过它损失才归零，默认 0.5 |
| `distance_metric` | `'cosine'`（默认）、`'euclidean'`、`'manhattan'`，或自定义 `(x, y) -> distances` 的 callable |
| `mrl_dims` | 见上 |

## OnlineContrastiveLoss

只保留批内的难样本对：正样本对比最近负样本还远的、负样本对比最远正样本还近的才参与损失，已排对的简单对不贡献梯度。难对选择在每个 microbatch 内独立进行；某侧不足两对时退化为该侧均值。参数与 `ContrastiveLoss` 相同。

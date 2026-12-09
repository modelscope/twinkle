# 排序与分类损失

打分头（reranker、序列分类、奖励模型、PPO critic）的损失。模型侧由 `task_type` 决定 forward 产出什么（见 [任务处理器](../任务处理器/InputProcessor.md)），损失读对应的输出键。

## PointwiseRerankerLoss

每个 (query, document) 对独立做二元相关性判断：`outputs` 的分数与 `inputs['labels']`（0/1）过 `BCEWithLogitsLoss`。各候选之间没有关联，学到的是可校准的绝对分。没有构造参数。

## ListwiseRerankerLoss

在每个 query 的候选列表内做 softmax 交叉熵：从负样本中挑出正样本。batch 是各 query 组的拼接，每组一个正样本开头、后跟它的负样本，`inputs['labels']` 形如 `[1, 0, 0, 0, 1, 0, ...]`，每个 `1` 开启新组。只训练组内相对顺序，绝对分可以漂移。

| 参数 | 含义 |
|---|---|
| `temperature` | softmax 前除 logits，小于 1 时分布更尖、对排最前的负样本压得更狠，默认 1.0 |
| `min_group_size` | 候选数少于它的组跳过，默认 2（只有正样本的组没有排序信号，softmax 恒为 1） |

## SeqClsLoss

序列分类，按 `problem_type` 分派到三种目标，数值与 HF `*ForSequenceClassification` 一致：

| 参数 | 含义 |
|---|---|
| `problem_type` | 必填，不推断：`'regression'`（MSE）、`'single_label_classification'`（交叉熵）、`'multi_label_classification'`（BCE-with-logits） |
| `num_labels` | 类别数 / 回归输出维数 |

## RewardLoss

奖励模型的成对 Bradley-Terry 损失：batch 按 chosen/rejected 交错排列，`outputs['logits']` 是每条的标量分（`[B, 1]` 会展平），损失为 `-log σ(r_chosen - r_rejected)`。

| 参数 | 含义 |
|---|---|
| `center_rewards_coefficient` | 大于 0 时附加 `coef × mean((r_chosen + r_rejected)²)`，把奖励幅度约束在 0 附近——奖励模型只差一个加性常数，不加这项分数会漂移；默认 0 关闭 |

## PPOValueLoss

PPO critic 的裁剪 value 损失，只在响应 token 上计分：

`0.5 × max((v - returns)², (clip(v, v_old ± cliprange_value) - returns)²)`，再乘 `vf_coef`。

| 参数 | 含义 |
|---|---|
| `cliprange_value` | value 相对 rollout 时估计的最大偏移，默认 0.2 |
| `vf_coef` | value 目标的权重，默认 1.0 |
| `ignore_index` | 不计分的 label，默认 -100 |

forward 关键字：`outputs['values']`、`old_values`、`returns` 三者都必须给（后两个按样本平铺的列表或对齐 tensor），缺一报错。配套指标见 [PPOValueMetric](../指标/PPOValueMetric.md)。

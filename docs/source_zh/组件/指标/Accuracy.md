# Accuracy

`Accuracy` 统计训练或评估时的 token 级准确率：`outputs['logits']` 在每个监督位置 argmax，与 `inputs['labels']` 比较。

```python
from twinkle.metric import Accuracy
from twinkle.data_format import InputFeature, ModelOutput
metric = Accuracy(device_mesh=..., process_group=..., strategy='token')
metric.accumulate(InputFeature(labels=...), ModelOutput(logits=...))
...
_metric = metric.calculate()
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `strategy` | `'token'`（默认）每个监督位置独立计分；`'seq'` 一行算一个样本，只有该行全部监督 token 都对才算对，没有监督 token 的行不计入 |
| `device_mesh` / `process_group` | 跨 DP 组聚合用，见 [构建指标](Building-Metrics.md) |

## 统计范围

只有 `labels != -100` 且落在 `completion_mask` 内的位置才计入分母，与 loss 的监督范围一致；有 `completion_mask` 时取二者交集。`labels` 与 `logits` 长度不一致时按 `logits` 的长度右对齐。

以下情况直接跳过本次 `accumulate`：`labels` 或 `logits` 缺失（pairwise 目标、池化头、fused linear CE 前向都不产生 `logits`）；`labels` 是浮点（回归 / value 目标，argmax 没有意义）。

## 输出

| 键 | 含义 |
|---|---|
| `accuracy` | 正确数 / 总数，两位小数字符串 |
| `correct_tokens` / `total_tokens` | `strategy='token'` 时的正确数与总数 |
| `correct_sequences` / `total_sequences` | `strategy='seq'` 时的正确数与总数 |

总数为 0 时返回 `{}`。`TransformersModel(acc_strategy='seq')` 可把默认指标的策略改成序列级。

> `Accuracy` 不接受 `List[InputFeature]`（Megatron 路径）。

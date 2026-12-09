# LossMetric

`LossMetric` 汇总 loss、梯度范数与可训练 token 数，是模型默认自带的指标（训练与评估状态各一份）。

```python
from twinkle.metric import LossMetric
from twinkle.data_format import InputFeature, ModelOutput
metric = LossMetric(device_mesh=..., process_group=..., is_training=True)
metric.accumulate(InputFeature(labels=...), ModelOutput(loss=...), grad_norm=...)
...
_metric = metric.calculate()
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `is_training` | 默认 `True`。`False` 时（评估用）不输出 `train/n_trainable_tokens`，避免评估 token 数混进训练键 |
| `device_mesh` / `process_group` | 跨 DP 组聚合用，见 [构建指标](Building-Metrics.md) |

## accumulate

`outputs` 没有 `loss` 时跳过。`loss_reduction`（训练循环透传）为 `'sum'` 时，从 `outputs['num_tokens']` 取 token 数，没有则按 `labels >= 0` 的位置数兜底；其他 reduction 只累计 loss 和 microbatch 次数。`grad_norm` 由训练循环透传，非 `None` 时覆盖上一次的值。`outputs['channel_loss']`（`{channel: [loss_sum, token_count]}`，由 `ChannelLoss` 产生）按 channel 累加。

## 输出

| 键 | 含义 |
|---|---|
| `loss` | 有 token 数时按 token 平均，否则按 microbatch 平均；五位小数字符串 |
| `grad_norm` | 各 rank 上最近一次 `grad_norm` 的最大值；没有任何 rank 传过时不输出 |
| `train/n_trainable_tokens` | 全局可训练 token 数，仅 `is_training=True` |
| `loss_<channel>` | 按 `inputs['channel']` 分组的 token 平均 loss，每个 channel 一个键 |

# PPOValueMetric

`PPOValueMetric` 统计 PPO critic（value 模型）的拟合情况：value 均值、回报均值、value 裁剪率与可解释方差。挂在 critic 模型的训练状态上，与 `PPOValueLoss` 配套：

```python
critic.set_loss('PPOValueLoss')
critic.add_metric(PPOValueMetric, epsilon=VALUE_CLIP)
# critic 的 forward 时把旧 value 与回报一起传入
critic.forward_backward(inputs, old_values=old_values, returns=returns, advantages=advantages)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `epsilon` | value 裁剪范围，`|v - v_old| > epsilon` 的 token 计为被裁剪，默认 0.2 |
| `ignore_index` | 不计分的 label，默认 -100 |

## accumulate 读的关键字

| 键 | 含义 |
|---|---|
| `outputs['values']` | 当前 critic 的逐 token value；缺失时跳过 |
| `inputs['labels']` | 只在 `!= ignore_index` 的位置统计 |
| `old_values` / `returns` | 旧 value 与回报，逐样本平铺的列表，按 microbatch 行数切片；任一缺失时跳过 |
| `advantages` | 可选，传了才输出 `train/advantage_*` |

## 输出

| 键 | 含义 |
|---|---|
| `train/value_mean` / `train/return_mean` | value 与回报的均值 |
| `train/value_clip_ratio` | 被裁剪的 token 占比 |
| `train/explained_variance` | `1 - Var(returns - values) / Var(returns)`，越接近 1 表示 critic 拟合越好 |
| `train/advantage_mean` / `train/advantage_std` | 优势的均值与标准差（传了 `advantages` 时） |

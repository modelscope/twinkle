# GRPOMetric

`GRPOMetric` 统计策略更新时的 token 级 logp、KL、裁剪率、熵与采样端对账，用于诊断训练是否偏离 rollout 策略。挂在训练状态上：

```python
model.set_loss('GRPOLoss', epsilon=grpo_epsilon)
model.add_metric('GRPOMetric', is_training=True, epsilon=grpo_epsilon)
# 训练 forward 时把 rollout 的 logp 与优势一起传入
model.forward_backward(inputs, old_logps=old_logps, advantages=advantages)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `epsilon` / `epsilon_high` | 裁剪下界 / 上界，默认 0.2；`epsilon_high=None` 时取 `epsilon` |
| `temperature` | 采样温度。采样时的 logp 已除以温度，这里乘回去恢复 T=1 的 logp；`logp_diff` / `approx_kl` 不受影响 |
| `ignore_index` | 不计分的 label，默认 -100 |
| `top_k_kl` | 大于 0 时记录 KL 最高的 K 个 token（样本序号、位置、token id、KL、ratio、新旧 logp） |

## accumulate 读的关键字

| 键 | 含义 |
|---|---|
| `outputs['logps']` | 当前策略的逐 token logp；`outputs['entropies']` 可选 |
| `inputs['labels']` | 只在 `!= ignore_index` 的位置统计 |
| `old_logps` | rollout 策略的逐样本 logp（每条样本一个列表），或与 `logps` 同形状的 tensor |
| `advantages` | 逐样本优势，用于按符号门控裁剪统计 |
| `sampler_logps` | 可选，推理引擎在采样时返回的 logp，用于与训练侧重算的 logp 对账 |

`old_logps` / `advantages` / `sampler_logps` 按样本平铺的列表，按每个 microbatch 的行数切片对齐；某 microbatch 没有 `labels` 时跳过它并推进游标。

## 输出

| 键 | 含义 |
|---|---|
| `train/policy_confidence` | `exp(mean_new_logp)`，策略对生成 token 的平均置信度 |
| `train/mean_new_logp` / `train/mean_old_logp` | 当前策略 / rollout 策略的平均 logp |
| `train/n_trainable_tokens` | 监督 token 总数 |
| `train/logp_min`、`train/logp_frac_lt_5`、`train/logp_frac_lt_10` | logp 低于 -5 / -10 的 token 占比，用于发现异常低概率 token |
| `train/logp_diff_mean` | 新旧 logp 差的均值 |
| `train/approx_kl` | Schulman K3 估计器 `exp(d) - d - 1`，`d = logp_new - logp_old` |
| `train/token_kl_max` / `train/token_ratio_max` | 单 token 的 KL 与 ratio 最大值 |
| `train/ratio_oob_low` / `train/ratio_oob_high` | ratio 超出 `[1-ε, 1+ε_high]` 的 token 占比，不看优势符号 |
| `train/entropy` | 平均 token 级熵（有 `entropies` 时） |
| `train/clip_ratio_low` / `train/clip_ratio_high` / `train/clip_ratio` | 被裁剪的 token 占比（需要 `advantages`） |
| `train/sampler_logp_mae` / `train/sampler_logp_max_abs` | 与采样端 logp 的平均 / 最大绝对偏差（需要 `sampler_logps`） |
| `train/sampler_token_delta` | 训练侧 token 数减采样端给出的 token 数，应恒为 0 |
| `_high_kl_records` | `top_k_kl > 0` 时的记录列表；下划线前缀表示它不是数值指标，recipe 可以 `pop` 出来自行处理 |

旧 logp 相关键只在本次 `accumulate` 真正拿到可对齐的 `old_logps` 时输出。

## 变体

裁剪统计由 `_accumulate_clip` 决定，其余统计与 `GRPOMetric` 相同：

| 类 | 裁剪统计方式 |
|---|---|
| `PPOMetric` | 同 `GRPOMetric`，token 级 ratio、按优势符号门控 |
| `GSPOMetric` | 序列级：每条序列的 logp ratio 取几何平均后再判上下界，按序列优势门控 |
| `CISPOMetric` | 不按优势符号门控的 token 级越界率 |
| `DISMetric` | 同 `CISPOMetric`，`epsilon_high` 默认 5.0（与 `DISLoss` 的拒绝上界一致） |

# 融合与分组损失

## LigerFusedLinearCrossEntropyLoss

把最后的 `lm_head` 矩阵乘与交叉熵融合进一个 Liger kernel，整块 `[B, T, V]` logits 从不物化，是大词表模型（如 Qwen3.5-35B-A3B，V≈151k）的显存与带宽优化。数值与 `CrossEntropyLoss(reduction='sum')` 一致。

```python
model.set_loss(LigerFusedLinearCrossEntropyLoss, reduction='sum')
```

| 参数 | 含义 |
|---|---|
| `ignore_index` | 不计分的 label，默认 -100 |
| `reduction` | `'sum'`（默认）或 `'mean'`，语义同 `CrossEntropyLoss` |
| `label_smoothing` | 透传给 Liger，默认 0 |
| `softcap` | logit softcap（如 Gemma），`None` 关闭 |

与模型 forward 的约定：它声明 `fused_lm_head=True`，forward 在 `TransformersFusedCEPatch` 下把 `lm_head` 换成 identity，`outputs['logits']` 实际是最后隐状态 `[B, T, H]`，`lm_head` 模块放在 `outputs['lm_head']`，损失拿二者调融合 kernel。labels 已由模板左移，这里不再移位。需要真 logits 的 forward（`return_logits`、采样回放）没有 `outputs['lm_head']`，损失透明回退到普通 CE，数值相同。

融合 kernel 任何失败（后端不支持该形状、Triton 编译失败、版本不匹配、kernel 内 OOM）都会记一次 warning 并标记融合路径失效，之后直接用 `F.linear(hidden, lm_head.weight)` 物化 logits 走普通 CE，不再重试。设备分派交给 Liger 自己（CUDA Triton / Ascend 后端），损失类不做设备探测。

## LigerFusedLinearGRPOLoss

同样的融合思路用于 GRPO：`lm_head` + 策略梯度损失在一个 kernel 里算，不物化 logits。

| 参数 | 含义 |
|---|---|
| `beta` | KL 惩罚系数，0 不需要参考模型 |
| `epsilon` / `epsilon_high` | 裁剪下 / 上界 |
| `temperature` | kernel 内对 logits 的采样温度 |
| `loss_type` | Liger 的变体集合：`'grpo'`（默认，序列内平均再批平均）、`'bnpo'`、`'dr_grpo'`、`'dapo'`、`'cispo'`、`'sapo'`、`'luspo'`、`'vespo'` |
| `max_completion_length` | `loss_type='dr_grpo'` 时必填 |
| `importance_sampling_level` | `'token'`（默认）或 `'sequence'` |
| `sapo_temperature_pos` / `sapo_temperature_neg` | SAPO 变体的正 / 负侧温度 |
| `compiled` | 用 `torch.compile` 编译 kernel 调用 |
| `ignore_index` | 不计分的 label |

失败回退与 `LigerFusedLinearCrossEntropyLoss` 相同：回退到 `GRPOLoss` 的普通路径。

## ChannelLoss

`CrossEntropyLoss` 的分组统计版：训练目标不变，额外按 `inputs['channel']`（样本级元数据，每行属于一个 channel）输出 `channel_loss = {channel: [loss_sum, token_count]}`，`LossMetric` 据此给出 `loss_<channel>` 分组日志。没有额外构造参数，继承 `CrossEntropyLoss` 的全部参数。

# GRPO 损失

`GRPOLoss` 是 RL 训练的策略梯度损失：按 token 的重要性比率 `π_θ/π_old` 做 PPO 裁剪代理目标，可加对参考策略的 KL 惩罚与熵奖励。它是 `PPOLoss`、`GSPOLoss`、`CISPOLoss` 等一系列变体的基类，见 [策略梯度变体](Policy-Gradient-Variants.md)。

```python
model.set_loss('GRPOLoss', epsilon=0.2, beta=0.0)
model.forward_backward(inputs, old_logps=old_logps, advantages=advantages, ref_logps=ref_logps)
```

## forward 关键字

这些由训练循环随 `forward_backward` 传入，损失按需读取：

| 键 | 含义 |
|---|---|
| `outputs['logps']` | 当前策略在 `labels` 位置的 log 概率；没有时用 `outputs['logits']` 自己 gather |
| `old_logps` | rollout 策略的逐 token logp，按样本平铺的列表或与 `logps` 对齐的 tensor；`None` 时视为 on-policy（ratio = 1） |
| `advantages` | 逐样本或逐 token 的优势；`None` 时返回不参与梯度的 0 |
| `ref_logps` | 参考策略的逐 token logp，`beta > 0` 时用于 KL 惩罚 |
| `rollout_logps` | 采样引擎自己返回的 logp，用于训练侧与采样侧的偏差校正 |
| `truncated` | 每条样本是否因超长被截断 |
| `teacher_logps` | 教师模型的 logp，SDAR 蒸馏项用 |
| `rollout_topk_ids` / `rollout_topk_logps` | 采样端的 top-k 结果，score centering 用 |

## 计分范围

只在 `labels != ignore_index` 且 `completion_mask == 1` 的位置计分：前者是"该训练的位置"，后者是"策略自己采出来的位置"。工具调用结果、用户回合等由外部生成的 token 有 labels 但 `completion_mask=0`，对 SFT 仍可训练，对策略梯度没有采样 logp 可以比，排除在外。

## 基础参数

| 参数 | 含义 |
|---|---|
| `epsilon` / `epsilon_high` | 裁剪下界 `1-ε` / 上界 `1+ε_high`，默认 0.2 / 同 `epsilon`；`CISPOLoss` 改为在 `1+ε_high` 处截断 IS 权重 |
| `beta` | KL 惩罚系数（k3 估计器 `exp(r) - r - 1`，`r = ref_logps - logps`），0 关闭 |
| `entropy_coef` | 熵奖励系数，从逐 token 损失中减去 `entropy_coef × H`；开启后 `require_entropy=True` |
| `ignore_index` | 不计分的 label，默认 -100 |
| `enable_sampling_replay` | 开启采样回放：要求 `old_logps`、由 forward 自己算 `logps`，不支持 KL 惩罚与熵奖励，也不接受 `completion_mask=0` 的回合 |

逐 token 损失为 `-min(ratio·A, clip(ratio, 1-ε, 1+ε_high)·A)`，base 路径的 log ratio 先截到 ±5。默认聚合是每条序列内按 token 平均、再对序列平均（每条序列等权，与长度无关），`num_tokens=0`。`micro_batch_scale` 按 microbatch 样本数占比缩放。

## 高级控制

以下参数默认全关；任一开启后走"configured"路径，它重算代理目标与聚合并不再调用变体类的 `_reduce_loss`，所以与覆盖了 `_reduce_loss` 的变体（`REALLoss`、`DROLoss`、`DPPOTVLoss`、`DPPOKLLoss`、`GeoMeanLoss`、`ClipCovLoss`、`KLCovLoss`）同时使用会报错。

| 参数 | 含义 |
|---|---|
| `importance_sampling_level` | `'token'`（默认）逐 token ratio；`'sequence'` 用序列平均 log ratio 广播到每个 token（GSPO）；`'sequence_token'` 梯度经过逐 token logp、序列权重 detach 后随行。此项在 base 路径也生效 |
| `delta` | dual-clip：ratio 再截到 `max=delta`，对负优势 token 的过大 ratio 做下限保护 |
| `top_entropy_quantile` | 小于 1 时只保留熵最高的该比例 token 计分 |
| `log_entropy` | 通过 `channel_loss['entropy']` 输出平均熵 |
| `overlong_filter` | `truncated=True` 的样本整条不计分 |
| `rollout_importance_sampling_mode` | 用 `rollout_logps` 校正训练侧与采样侧的偏差：`'token_truncate'` / `'token_mask'` 把 `π_old/π_rollout` 截断 / 置零于 `rollout_importance_sampling_threshold`，`'sequence_truncate'` / `'sequence_mask'` 按序列平均 ratio 处理 |
| `log_rollout_offpolicy_metrics` | 通过 `channel_loss['rollout_log_ratio']` 输出 `old_logps - rollout_logps` 的平均绝对值 |
| `off_policy_sequence_mask_delta` | 序列平均 `(old - logp) > δ` 且平均优势为负的样本整条不计分 |
| `loss_type='fipo'` | FIPO：逐 token 损失乘以 detach 的未来 KL 影响权重；`fipo_decay_rate` 是衰减率（`γ = 2^(-1/decay)`），`fipo_clip_range` / `fipo_clip_high_only` 截断权重，`fipo_safety_threshold` 对负优势且 ratio 过大的 token 把权重压到 [0.8, 1] |
| `sdar_loss_coef` | 大于 0 时加 SDAR 项：用 `teacher_logps` 做置信度门控（`sdar_gate_beta`）的蒸馏，需要 `outputs['logits']` |
| `score_centering` | 只允许 `loss_type='gpg'`：用采样端 top-k（`score_centering_top_k`）校正训练侧分数中心的偏差，需要 `outputs['logits']` |

`loss_type` 的 `'dapo'`、`'bnpo'`、`'dr_grpo'` 只是让 `delta` 的 dual-clip 参与计算，不做其他改动；聚合成对应变体的行为请直接用那些类。

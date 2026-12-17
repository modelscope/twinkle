# DPO 损失

偏好优化损失直接用偏好数据对齐策略，不训练显式奖励模型。`DPOLoss`、`SimPOLoss`、`CPOLoss`、`ORPOLoss` 要求 batch 按 `[chosen_1, rejected_1, chosen_2, rejected_2, ...]` 交错排列；`KTOLoss` 处理不成对的单条反馈。它们共享 `PreferenceLossBase` 的序列级 logp 计算与 chosen/rejected 拆分。

```python
model.set_loss('DPOLoss', beta=0.1, loss_type='sigmoid')
# 参考模型先算一遍（禁用 LoRA），结果随训练 forward 传入
ref_outputs = model.forward_only(inputs=dpo_batch, disable_lora=True)
model.forward_backward(inputs=dpo_batch, ref_outputs=ref_outputs.result)
model.clip_grad_and_step()
```

## DPOLoss

Bradley-Terry 偏好目标：`-log σ(β · (log π(y_w|x) - log π_ref(y_w|x) - log π(y_l|x) + log π_ref(y_l|x)))`。

| 参数 | 含义 |
|---|---|
| `beta` | 温度，控制偏离参考策略的幅度，默认 0.1 |
| `loss_type` | 单个变体或变体列表（MPO 加权求和）：`'sigmoid'`（默认）、`'hinge'`、`'ipo'`、`'kto_pair'`、`'discopop'` |
| `loss_weights` | `loss_type` 为列表时逐变体的权重，长度须一致，不传则各 1.0 |
| `label_smoothing` | 软标签，仅 `'sigmoid'` 变体可用 |
| `reference_free` | 不用参考模型，logratio 只取策略侧 |
| `sft_weight` | chosen 响应上附加 SFT 项的权重，防止 likelihood displacement，默认 0 |
| `ld_alpha` | 长度去敏感系数：chosen/rejected 的共享前缀保持全权重，长度相关的后缀按 `ld_alpha` 降权（只作用于策略侧） |
| `discopop_tau` | DiscoPOP log-ratio 调制门的温度，默认 0.05 |
| `f_divergence_type` | 先对偏好差做 f-divergence 整形：`'reverse_kl'`（默认）、`'forward_kl'`、`'js_divergence'`、`'alpha_divergence'`；前两者退化为原始 Bradley-Terry 差 |
| `f_alpha_divergence_coef` | `alpha_divergence` 分支的系数，默认 0.5 |
| `ignore_index` | 不计分的 label，默认 -100 |

forward 关键字：`outputs['logps']`（或 `logits`）给策略侧；参考侧可用 `ref_outputs['logps']`、`ref_logps`，或直接给序列级的 `ref_chosen_logps` / `ref_rejected_logps`。`reference_free=True` 时不需要参考输入。

## KTOLoss

不成对偏好：每条 completion 只带一个二元标签（可取 / 不可取），对参考点 `z_KL` 而不是配对样本打分。

| 参数 | 含义 |
|---|---|
| `beta` | 隐式奖励的温度，默认 0.1 |
| `desirable_weight` / `undesirable_weight` | 可取 / 不可取样本项的权重，用于抵消两类样本的数量不平衡，默认都是 1.0 |

forward 关键字：`label`（每条样本的布尔标签）、`ref_outputs` / `ref_logps`、`z_kl`。`z_kl` 是训练循环用错配 prompt-completion 对（KL batch）算出的 detach、clamp 过的 KL 估计，由调用方归约成标量传入；`None` 时锚在 0。

## SimPOLoss

无参考模型，用长度归一化的序列 logp 差作为奖励：`-log σ(β · (avg_logp_chosen - avg_logp_rejected) - γ)`。

| 参数 | 含义 |
|---|---|
| `beta` | 温度，默认 2.5 |
| `gamma` | 目标奖励 margin，默认 0.5 |

## CPOLoss

偏好目标加行为克隆项：chosen 上的 NLL 乘 `bc_coef`（默认 1.0）加到偏好损失上；`beta` 默认 0.1。不需要参考模型。

## ORPOLoss

SFT 与偏好对齐合一：chosen 上的 NLL 加 `lambda_orpo`（默认 0.1）加权的对数赔率比项。不需要参考模型。

> 配套的统计指标是 `DPOMetric`，见 [DPOMetric](../指标/DPOMetric.md)；它读同样的 `ref_outputs` / `ref_logps`。

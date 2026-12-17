# 策略梯度变体

下面的损失都继承 `GRPOLoss`，共享它的 forward 关键字（`old_logps`、`advantages`、`ref_logps`）、计分范围与 KL 惩罚，只在重要性权重、逐 token 损失或聚合方式上改动。`epsilon`、`beta`、`entropy_coef` 等基础参数见 [GRPO 损失](GRPOLoss.md)。

```python
model.set_loss('GSPOLoss', epsilon=0.2)        # 名称见 twinkle.loss.torch_loss_mapping
model.set_loss(DISLoss, epsilon=0.3, epsilon_high=5.0)
```

也可以直接构造后交给 `set_loss`（`beta` 默认 0，即不加参考 KL 惩罚）：

```python
from twinkle.loss import GSPOLoss, SAPOLoss, CISPOLoss, BNPOLoss, DRGRPOLoss

loss_fn = GSPOLoss(epsilon=0.2, beta=0.01)                       # 序列级 ratio
loss_fn = SAPOLoss(beta=0.01, tau_pos=1.0, tau_neg=1.0)          # sigmoid 软门控
loss_fn = CISPOLoss(epsilon=0.2, epsilon_high=4.0, beta=0.01)    # 截断 IS 权重
loss_fn = BNPOLoss(epsilon=0.2, beta=0.01)                       # microbatch 内归一化
loss_fn = DRGRPOLoss(epsilon=0.2, beta=0.01)                     # 固定分母
model.set_loss(loss_fn)
```

## 改重要性权重的粒度

| 类 | 含义 |
|---|---|
| `PPOLoss` | 同 `GRPOLoss` 的裁剪代理目标，只换聚合：`loss_agg_mode='token-mean'`（默认）对全部有效 token 平均；`'seq-mean-token-mean'` 先序列内平均再对序列平均 |
| `GSPOLoss` | `GRPOLoss(importance_sampling_level='sequence')` 的别名：用序列平均 log ratio 作为整条序列的 ratio（GSPO） |

## 改逐 token 损失

| 类 | 含义 |
|---|---|
| `CISPOLoss` | CISPO：`-clamp(ratio, max=1+epsilon_high).detach() × A × logp`，重要性权重截断后作为策略梯度的权重，token 级平均 |
| `DISLoss` | CISPO 的拒绝式变体：ratio 离开 `(1-epsilon, 1+epsilon_high)` 的 token 权重置 0；默认区间更宽（0.3 / 5.0），只拒绝明显过期的 token；`detach_importance_weight=True` 默认截断梯度，只允许 token 级 IS |
| `SAPOLoss` | 用 sigmoid 软门控代替硬裁剪：`-4/τ · σ(τ · (ratio-1)) × A`，正优势用 `tau_pos`、负优势用 `tau_neg`（默认都是 1） |
| `GPGLoss` | REINFORCE：`-logp × A`，不用重要性比率也不裁剪 |
| `DROLoss` | 直接奖励优化：`-(logp × A - 0.5 · dro_beta · (logp - old_logp)²)`，用二次惩罚约束更新幅度，不算参考 KL |
| `GeoMeanLoss` | GMPO：逐 token log ratio 做悲观裁剪（取带符号 log ratio 与其截断版的较小者），序列内平均后取指数作为序列 ratio，乘序列平均优势，再对序列平均 |
| `DPPOTVLoss` | DPPO（总变差阈值）：`|π_θ - π_old|` 超过阈值（复用 `epsilon_high` / `epsilon`）的 token 掩掉，其余用截断比率 × logp；`clip_ratio_c` 截断比率上限 |
| `DPPOKLLoss` | DPPO（二元 KL 阈值）：同上，阈值改用二元 KL `old_p·(log old_p - log p) + (1-old_p)·log((1-old_p)/(1-p))` |
| `ClipCovLoss` | Clip-Cov：在裁剪后的 token 中，把优势与 logp 协方差落在 `(clip_cov_lb, clip_cov_ub)` 内的 token 随机挑出 `clip_cov_ratio` 比例置零损失 |
| `KLCovLoss` | KL-Cov：对协方差最高的 `kl_cov_ratio` 比例 token 额外加 `ppo_kl_coef × |logp - old_logp|` 惩罚 |
| `REALLoss` | 组级软约束：每条序列的 score 是平均 log ratio，在 `num_generations` 大小的生成组内对正、负优势成员做 log-sum-exp 软约束（温度 `real_tau`）；全正或全负的组跳过 |

## 改归一化分母

| 类 | 含义 |
|---|---|
| `BNPOLoss` | `token_mean_scope='micro'`（默认）在每个 microbatch 内按 token 平均，再对各 microbatch 等权；`'global'` 返回 token 求和与 `num_tokens`，由模型按全局 token 数归一化 |
| `DRGRPOLoss` | 用固定分母 `batch_size × max_completion_length`，分母不随 batch 内实际响应长度变化 |

> `REALLoss`、`DROLoss`、`GeoMeanLoss`、`DPPOTVLoss`、`DPPOKLLoss`、`ClipCovLoss`、`KLCovLoss` 覆盖了 `_reduce_loss`，不能同时开启 `GRPOLoss` 的高级控制（dual-clip、熵过滤、rollout 校正等），组合会在构造时报错。

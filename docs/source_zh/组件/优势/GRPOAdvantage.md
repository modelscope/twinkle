# GRPOAdvantage

GRPO（Group Relative Policy Optimization）的优势：同一 prompt 的 `num_generations` 个样本为一组，每个样本的优势等于奖励减去组内均值，再按 `scale_rewards` 归一化。

## 用法

```python
from twinkle.advantage import GRPOAdvantage

advantage = GRPOAdvantage(num_generations=4, scale_rewards='none')
targets, summary = advantage(trajs, scores=scores, ref_out=ref)
```

只需对标量奖励计算时用 `compute_advantages`：

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 个 prompt × 4 个样本
advantages = compute_advantages(rewards, num_generations=4, scale_rewards='none')
# 第一组减均值 0.5: [-0.5, 0.5, -0.5, 0.5]
# 第二组减均值 0.25: [0.75, -0.25, -0.25, -0.25]
```

`scale_rewards` 的四种取值：

- `group`：减组均值后除以组内奖励 std，默认
- `batch`：除以整个 batch 的奖励 std
- `none`：只减组均值，不归一化
- `gdpo`：每个奖励函数先在组内做 Z-score，按 `reward_weights` 加权求和后再做一次 batch Z-score，需要二维 `[N, n_funcs]` 的奖励矩阵

## 注意事项

- `num_generations == 1` 时组均值就是样本自身，优势恒为零。此时返回全零并给出 warning，不会退化为无基线的 REINFORCE 或按 batch 归一化；需要有效基线就增大 `num_generations`。
- 奖励为 NaN 的样本（例如判分超时）不参与组均值与 std 计算，该样本优势为 0。
- `kl_in_reward=True` 时先按 `beta * kl_values` 从奖励中扣除 KL 再分组；`kl_kind` 决定 KL 的估计方式，GRPO 默认 `k3`。
- 多个 ORM 时 `reward_weights` 先把逐函数奖励折叠为单个奖励再分组。

训练侧用 `advantage(rows, ref_out=..., scores=...)` 调用，返回写好 advantage 的轨迹副本与汇总指标。每个 prompt 的生成数量由 `SamplingParams(num_samples=N)` 决定，从响应的 `sequences` 读取各条生成结果；训练还需要对齐的 labels 和旧策略 logprobs，仅传 advantages 不足以完成正确的训练。完整流程见 [GRPO 训练示例](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py)。

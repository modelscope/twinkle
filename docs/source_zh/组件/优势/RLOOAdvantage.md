# RLOOAdvantage

RLOO（Reinforcement Learning Leave-One-Out）的优势：每个样本的基线是组内其他 `K-1` 个样本的奖励均值，`advantage_i = reward_i - (sum(group) - reward_i) / (K - 1)`。样本自身的奖励不进入基线，基线的偏差比 GRPO 的组均值更小，样本数多时更明显。

## 用法

```python
from twinkle.advantage import RLOOAdvantage

advantage = RLOOAdvantage(num_generations=4, scale_rewards='none')
targets, summary = advantage(trajs, scores=scores, ref_out=ref)
```

只需对标量奖励计算时用 `compute_advantages`：

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 个 prompt × 4 个样本
advantages = compute_advantages(rewards, num_generations=4, advantage_estimator='rloo', scale_rewards='none')
# 第一组第一个样本: 0.0 - mean([1.0, 0.0, 1.0]) = -0.667
```

`scale_rewards` 的取值与 `GRPOAdvantage` 相同：`group`，`batch`，`none`，`gdpo`。

## 注意事项

- `num_generations <= 1` 或奖励数不能被 `num_generations` 整除时直接报 `ValueError`，每个 prompt 至少采样两个样本。
- 奖励为 NaN 的样本不进入任何基线，自身优势为 0；一组只剩一个有效样本时没有“其他样本”可平均，基线为 NaN 并置零。
- `kl_in_reward`、`reward_weights` 的行为与 `GRPOAdvantage` 一致。

训练侧用 `advantage(rows, ref_out=..., scores=...)` 调用。每个 prompt 的生成数量由 `SamplingParams(num_samples=N)` 决定，从响应的 `sequences` 读取各条生成结果；训练还需要对齐的 labels 和旧策略 logprobs，仅传 advantages 不足以完成正确的训练。完整流程见 [GRPO 训练示例](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py)，把优势估计器换成 `RLOOAdvantage` 并为每个 prompt 至少生成两个样本。

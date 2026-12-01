# StepReturnAdvantage

`StepReturnAdvantage` 用于多轮 Agent 轨迹的逐轮信用分配。普通
`GRPOAdvantage` 把 episode 级 advantage 广播到整条回答，本组件则利用每个 turn 的
环境奖励计算折扣回报，并将对应的 advantage 只展开到该 turn 的可训练 token。

仓库同时提供一条显式 opt-in 的数据面：

- `MultiTurnRollout(track_step_returns=True)` 记录 action span、逐轮 reward 和
  可训练 token 数；
- 原生 TransferQueue 路径只对 StepReturn context 保留这些字段；
- `AdvantageWorker` 根据 context 配置选择 `GRPOAdvantage` 或
  `StepReturnAdvantage`；
- `TrainerWorker` 接收 token-level advantage 并交给现有 `GRPOLoss`。

默认 `track_step_returns=False`。普通 GRPO context 不写 step-return 字段，
trajectory 和 TransferQueue schema 与未启用该能力时一致。

## 计算方式

第 `k` 个 turn 的回报为：

```text
G_k = sum_{j >= k} gamma ** (j - k) * r_j + gamma ** (T - k) * R
```

其中：

- `r_j` 是第 `j` 个 turn 的 step reward；
- `R` 是该 episode 的 terminal reward；
- `T` 是该 episode 的 turn 数；
- `gamma` 是折扣因子，取值范围为 `(0, 1]`。

计算得到逐轮回报后，组件按 turn 列分别执行 `group`、`batch` 或 `none`
归一化，并按照 `turn_token_counts` 将 advantage 重复写入该 turn 的 token。
因此不同 episode 可以有不同 turn 数，不需要补齐。

## 与 GRPO 的兼容性

未提供 step reward 时，样本级 `__call__` 直接委托给 `GRPOAdvantage`。

当所有 step reward 都为零时，无论 `gamma` 取何值，逐轮回报都退化为 terminal
reward。此时 `token_advantages` 同样委托给 `GRPOAdvantage`，再把结果广播到各
episode 的可训练 token。即使同一组内 episode 的 turn 数不同，结果也与旧 GRPO
路径一致。

多维 terminal reward 与 `GRPOAdvantage` 一样，先沿最后一维求和。

## 多轮轨迹字段

启用 `track_step_returns=True` 后，轨迹包含：

- `step_rewards`：每个 turn 的 step reward；未报告的 turn 记为 `0.0`；
- `turn_token_counts`：每个 turn 对应的可训练 token 数；
- `turn_spans`：每个 turn 的采样 token 在 `input_ids` 中的 action span；
- `step_credit_valid`：上述 span 与 trainable token 数是否通过一致性检查。

`step_credit_valid` 必须是显式布尔值 `True`。缺失、`None` 或 `False` 都会让
StepReturn 数据面或 `from_trajectories` fail-closed。

环境返回 `done=True` 时，rollout 会先追加当前 turn 的 observation 和 reward，
再以 `tool_stop=environment_done` 结束 episode，不会执行下一次 generation。

## 异步训练配置

StepReturn context 必须同时开启 advantage 和数据面：

```yaml
multi_turn:
  factory:
    class_path: package.module.make_episode

lora_contexts:
  - advantage:
      type: StepReturnAdvantage
      scale: group
      gamma: 1.0
    rollout:
      track_step_returns: true
```

factory 会收到 `track_step_returns` 参数，并应把它传给 `MultiTurnRollout`。
如果 StepReturn context 缺少多轮 factory、没有显式开启数据面，或
`allow_partial_rollout=true`，pipeline 会在构建阶段报错。

混合 context 时，其他 context 应使用：

```yaml
advantage:
  type: GRPOAdvantage

rollout:
  track_step_returns: false
```

非 StepReturn context 的 step-return 字段会在写入 TransferQueue 前移除，不会污染
默认 GRPO schema。

完整可运行示例见
[`cookbook/rl/async_rl/step_return`](https://github.com/modelscope/twinkle/tree/main/cookbook/rl/async_rl/step_return)。

## 直接使用算法接口

```python
from twinkle.advantage import StepReturnAdvantage

advantage_fn = StepReturnAdvantage(gamma=1.0)

# 每个 episode 的逐轮奖励和逐轮可训练 token 数
step_rewards = [[1.0, 0.0], [0.0, 1.0]]
turn_token_counts = [[12, 8], [10, 9]]
terminal_rewards = [0.0, 1.0]

token_advantages = advantage_fn.token_advantages(
    step_rewards,
    turn_token_counts,
    rewards=terminal_rewards,
    num_generations=2,
    scale='group',
)
```

返回值是 `list[list[float]]`。每个内层列表对应一个 episode，长度等于该 episode
所有 turn 的可训练 token 总数，顺序与该 episode 的可训练位置一致。

## 从经过校验的轨迹计算

```python
rows = advantage_fn.from_trajectories(
    trajectories,
    num_generations=2,
    scale='group',
)
```

轨迹必须同时满足：

- `step_credit_valid` 为布尔值 `True`；
- 包含 `step_rewards`；
- 包含 `turn_token_counts`；
- 各字段的 episode 数和 turn 数一致；
- token 数为非负整数。

`step_credit_valid` 缺失、为 `None` 或为 `False` 时都会直接报错。组件不会把缺失的
校验结果当作有效，也不会根据 span 猜测 token 数。

原生异步 TransferQueue 路径还要求 `turn_spans`，并用它恢复每个采样 action 的
token id。

一个合法的轨迹字典示例如下：

```python
trajectory = {
    'rewards': 1.0,
    'step_rewards': [0.5, 0.0],
    'turn_token_counts': [12, 8],
    'turn_spans': [[20, 32], [40, 48]],
    'step_credit_valid': True,
}
```

## 参数说明

- `gamma`：折扣因子，默认 `1.0`；
- `rewards`：episode 级 terminal reward；支持一维或最后一维为 reward 分量的二维张量；
- `num_generations`：每个 prompt 的生成数；
- `scale`：
  - `group`：按组内均值中心化，并按组内标准差缩放；
  - `batch`：按组内均值中心化，并按整个 batch 的标准差缩放；
  - `none`：按组内均值中心化，不做标准差缩放。

当 `num_generations=1` 且 `scale='group'` 时，与 `GRPOAdvantage` 相同，返回未中心化
的回报。

## 使用边界

- step reward 应能解释动作贡献，避免把无关 shaping 噪声放大到每个 turn；
- 调用方必须保证 `turn_token_counts` 准确覆盖策略生成的可训练位置；
- 默认 GRPO 路径不启用逐轮字段；只有显式 StepReturn context 才打开数据面；
- 如果组内某 episode 未到达某个 turn，该 turn 的统计只使用实际到达该 turn 的样本。

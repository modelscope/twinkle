# CompletionRewardMetric

`CompletionRewardMetric` 汇总 RL 训练循环里的 rollout 统计：奖励均值与标准差、completion 长度、生成与权重同步耗时。它不挂在模型上，而是 recipe 在循环里自己构造并调用：

```python
from twinkle.metric import CompletionRewardMetric

metrics = CompletionRewardMetric()
while ...:                                     # 每个 optimizer step
    metrics.reset()
    ...
    metrics.accumulate(
        None, None,
        rewards={'acc': rewards},               # {名称: 该 step 的奖励列表}
        completion_lengths=completion_lengths,  # 每条 completion 的 token 数
        generate_time=gen_time,                 # 本 step 采样耗时（秒）
        weight_sync_time=sync_time,             # 本 step 权重同步耗时（秒）
    )
    logger.info(metrics.calculate())
```

`inputs` / `outputs` 不使用，`device_mesh` / `process_group` 可以不传：它只统计 driver 传入的列表，不跨 rank 聚合，各 rank 的奖励须由调用方先收到 driver 上。

## accumulate 关键字

| 键 | 含义 |
|---|---|
| `rewards` | `Dict[str, List[float]]`，同名键的列表逐步拼接 |
| `completion_lengths` | `List[int]`，逐步拼接 |
| `generate_time` / `weight_sync_time` | 每次传入追加一个样本，`None` 不追加 |

## 输出

| 键 | 含义 |
|---|---|
| `train/<name>_reward` / `train/<name>_reward_std` | 每个奖励名称的均值与样本标准差（少于两个样本时为 0） |
| `train/completion_length` | completion 长度均值 |
| `profiling/Time taken: generate` | 生成耗时均值 |
| `profiling/Time taken: move_model_to_sampler` | 权重同步耗时均值 |

没有累积到的项不输出；`calculate` 不 `reset`，`reset` 由 recipe 在每个 step 开头调用。

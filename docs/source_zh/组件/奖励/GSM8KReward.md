# GSM8K 奖励

用于 GSM8K 数学题的四类奖励，标准答案从轨迹的 `user_data.ground_truth` 读取，补全取最后一个 assistant 轮次。

## GSM8KAccuracyReward

从补全末尾最多 500 字符中提取答案，优先取最后一个 `\boxed{...}`，没有则取 `####` 之后的数字，去掉逗号与空格后与标准答案比较（数值差小于 1e-5 算对，无法转数值时按字符串相等）。

```python
from twinkle.reward import GSM8KAccuracyReward

reward_fn = GSM8KAccuracyReward()
rewards = reward_fn(trajectories)
# rewards: List[float]，1.0 表示正确，0.0 表示错误
```

`GSM8KAccuracyReward.metric_payload(trajectories, ...)` 返回正确率等聚合指标，供 recipe 记录。

## GSM8KBrevityReward

补全含 `\boxed{}` 或 `####` 答案时，字符数不超过 `full_reward_length` 给满分，超出部分按 `decay_length` 线性衰减到 0；没有答案的补全记 0。

```python
reward_fn = GSM8KBrevityReward(full_reward_length=300, decay_length=3000)
```

## GSM8KAccuracyBrevityReward

正确性与简洁性的加权和，`components(trajectories)` 返回两项各自的分数列表，`metric_payload` 返回聚合指标。

```python
reward_fn = GSM8KAccuracyBrevityReward(accuracy_weight=1.0, brevity_weight=1.0)
rewards = reward_fn(trajectories)
accuracy, brevity = reward_fn.components(trajectories)
```

## GSM8KFormatReward

补全含 `\boxed{...}` 或 `####` 答案格式返回 1.0，否则 0.0。

```python
reward_fn = GSM8KFormatReward()
rewards = reward_fn(trajectories)
```

## MathVerifyAccuracyReward

用 math-verify 的解析与等价判断，和 AReaL 的判分口径一致。判分在带硬超时的持久子进程中执行，`timeout` 秒内未返回、解析失败或子进程异常时返回 NaN 而不是 0：NaN 表示该行没有信号，由 advantage 估计器计入缺失，不会拉低整组奖励。

```python
from twinkle.reward import MathVerifyAccuracyReward

reward_fn = MathVerifyAccuracyReward(precision=6, ground_truth_key='ground_truth', tail_chars=600, timeout=10.0)
```

- precision: 数值比较精度
- try_extract_without_anchor: 补全没有 `\boxed{}` 或 `$...$` 锚点时是否尝试抽取中间量，默认开启；锚定格式的补全不受影响
- tail_chars: 只解析补全末尾的字符数
- timeout: 单条判分的硬超时秒数

> GRPO 训练中通常把正确性与简洁性组合使用，例如 `GSM8KAccuracyBrevityReward`。

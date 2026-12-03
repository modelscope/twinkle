# OlympiadBench 奖励

用于 OlympiadBench 数学与物理竞赛题的三类奖励，补全取轨迹最后一个 assistant 轮次，标准答案从 `user_data.ground_truth` 读取。

## OlympiadBenchAccuracyReward

从 `\boxed{...}` 提取答案（支持嵌套大括号与转义 `\{`），对预测与标准答案做归一化（LaTeX 形式、单位、分数），再按归一化字符串匹配或带容差的数值比较判分。单答案取最后一个 `\boxed`；数值接近时按 `exp(-5 * 相对误差) * 0.99` 给部分分。`user_data.is_multiple_answer` 为真时进入多答案模式：标准答案按括号外的逗号拆分，得分是命中的答案数占比。

```python
from twinkle.reward import OlympiadBenchAccuracyReward

reward_fn = OlympiadBenchAccuracyReward()
rewards = reward_fn(trajectories)
# 1.0 精确匹配或容差内数值匹配；0 到 0.99 数值接近的部分分；0.0 错误
```

## OlympiadBenchFormatReward

格式分由三项相加，结果截断到 [0, 1]：

- 含 `\boxed{}` 答案：0.4
- 最后一个 `\boxed{` 距补全末尾不足 200 字符：0.3
- 归一化后全文只有一个一致的答案：0.3；超过两个不同答案时倒扣 0.3

```python
from twinkle.reward import OlympiadBenchFormatReward

reward_fn = OlympiadBenchFormatReward()
rewards = reward_fn(trajectories)
```

## OlympiadBenchQualityReward

作答质量的加权和 `0.4 * 推理 + 0.3 * 长度 + 0.3 * 独特性`：

- 推理：四个特征各占 0.25，上限 1.0：等式不少于 3 个；运算符不少于 5 个；出现逻辑连接词（所以、因此、thus、therefore 等）；末尾 500 字符内有结论词紧接 `\boxed`
- 长度：300 到 1500 字符为满分 1.0，更短线性上升，1500 到 3000 余弦下降到 0.5，超过 3000 继续缓降
- 独特性：按唯一 50 字符块（半重叠滑窗）比例与唯一 4-gram 比例的平均值衡量，重复内容越多分越低；不足 100 字符记 1.0

```python
from twinkle.reward import OlympiadBenchQualityReward

reward_fn = OlympiadBenchQualityReward()
rewards = reward_fn(trajectories)
```

> 三类奖励可以单独使用，也可以相加作为竞赛题 GRPO 训练的复合奖励。

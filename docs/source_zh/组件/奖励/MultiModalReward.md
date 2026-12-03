# 多模态奖励

`MultiModalAccuracyReward` 用于多模态 VQA（如 CLEVR）答案正确性，答案可能是数字、布尔值或短文本。补全取轨迹最后一个 assistant 轮次；符号判断用 `user_data.solution`（没有则用 `ground_truth`），字符串与数值匹配用 `user_data.ground_truth`。

判分顺序：

1. 用 math-verify 对整段补全与 `solution` 做符号等价判断，通过得 1.0
2. 未通过时，从补全的 `<answer>...</answer>` 标签提取答案，与 `ground_truth` 做大小写不敏感的字符串匹配
3. 仍不匹配时，把两边转为浮点数，差值小于 1e-5 得 1.0

以上都不满足记 0.0；`math_verify` 未安装时跳过第一步。

```python
from twinkle.reward import MultiModalAccuracyReward

reward_fn = MultiModalAccuracyReward()
rewards = reward_fn(trajectories)
# rewards: List[float]，1.0 表示正确，0.0 表示错误
```

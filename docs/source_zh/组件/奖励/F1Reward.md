
# F1Reward / CoTReward / ToolExploreReward

`twinkle_agentic.reward` 下三个面向 Agentic 轨迹的 `Reward`，与 `twinkle.reward` 下的奖励共用 [Reward 接口](Reward.md)：输入 `List[Trajectory]`，输出等长的 `List[float]`。

```python
from twinkle_agentic.reward import F1Reward, CoTReward, ToolExploreReward

reward = F1Reward()                                    # 只认 \boxed{...}
reward = F1Reward(r'Answer:\s*(.+)$')                  # 没有 \boxed 时用正则，取最后一个匹配
reward = ToolExploreReward(f1_threshold=0.5)
```

## F1Reward

| 构造参数 | 含义 |
|---|---|
| `answer_pattern` | 正则字符串或编译后的对象。优先取最后一个配平的 `\boxed{...}`；没有时取正则的最后一个匹配（有分组取第一组）；两者都没有时预测为空串 |

评分前对预测与标准答案做同一套归一化：转小写、去标点、去掉 `a` / `an` / `the`、长度不小于 4 的纯字母词做 Porter 词干化。之后按词计算 F1：

- 标准答案从 `user_data` 中所有 `('ground_truth', value)` 对读取，多个标准答案取最高 F1；没有标准答案时只有预测为空才得 1.0。
- 预测比标准答案多出的词全是数字或填充词（`long`、`about`、`total`、`approximately` 等 25 个度量与近似词）时记 1.0；标准答案比预测多出的词全是填充词时同样记 1.0。
- 否则 `f1 = 2pr / (p + r)`，没有共同词时为 0.0。

F1 是部分分，适合自由文本答案；需要精确匹配时用 `MathVerifyAccuracyReward` 一类奖励。

## CoTReward

把轨迹中全部 assistant 文本按换行拼接后统计推理步骤，奖励格式：

- 没有 `\boxed{`：0.0。
- 统计形如 `Step 1:` / `step 2.` 的行（大小写不敏感，忽略行首空白），去重后的步骤数 `n`：`3 <= n <= 6` 得 0.3，`n >= 7` 得 0.1，少于 3 步得 0.0。

无构造参数。它只看格式，不看答案是否正确，通常与正确性奖励相加使用。

## ToolExploreReward

先算与 `F1Reward` 相同的 F1，低于 `f1_threshold`（默认 0.5）直接记 0.0；达标后再看工具使用：

- 遍历 messages，每个带 `tool_calls` 的 assistant 轮次，看其后连续的 `tool` 消息里是否有内容非空且不以 `ERROR` 开头的；有则该轮次计一次成功调用。
- 成功调用数 `n_success`：0 次 → 0.0；1 到 3 次 → 1.0；超过 3 次 → 0.5。

目的是奖励“答对且用少量工具”的轨迹，抑制答对但反复调用工具的行为。`answer_pattern` 与 `F1Reward` 相同。

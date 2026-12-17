# Reward

Reward 对完成后的轨迹逐条打分：输入 `List[Trajectory]`，输出等长的 `List[float]`。标准答案与补全文本都从轨迹本身读取，不需要单独传入。

## 基本接口

```python
from twinkle.reward import Reward

class Reward:

    def __call__(self, trajectories: List[Trajectory], **kwargs: Any) -> List[float]:
        ...
```

两条读取规则：

- 补全文本：`twinkle.data_format.last_assistant_text(trajectory)` 取最后一个 assistant 轮次的文本，经过工具调用的对话可能有多个 assistant 轮次，打分对象是模型结束时的那一轮。
- 标准答案：`twinkle.data_format.ground_truth(trajectory, key='ground_truth')` 先读打包在 `user_data` 中的标签列，再读平铺的同名列；twinkle 流水线打包 `user_data`，swift 打分行保留平铺列，两种写法同一个 helper 都能读。

## 内置奖励

| 类 | 判断依据 | 构造参数 |
|---|---|---|
| `MathReward` | 提取 `\boxed{...}` 与标准答案比较 | `ground_truth_key='solution'` |
| `BoxedMathAccuracyReward` | 同上，读 `user_data.ground_truth` | 无 |
| `MathVerifyAccuracyReward` | 用 math-verify 做符号等价判断 | `precision=6`，`try_extract_without_anchor=True`，`ground_truth_key='ground_truth'`，`tail_chars=600`，`timeout=10.0`；抽取失败或超时返回 NaN |
| `FormatReward` | 补全同时含 `<think>...</think>` 与 `<answer>...</answer>` 返回 1.0，否则 0.0 | 无 |
| `DAPOMathReward` / `DAPOMathAccuracyReward` | 正确性减去超长惩罚 | `max_response_length`，`overlong_buffer_length`，`overlong_penalty_factor=1.0`，`score_tail_chars=300` |
| `GSM8KAccuracyReward` / `GSM8KBrevityReward` / `GSM8KAccuracyBrevityReward` | GSM8K 数值答案正确性、简洁性或两者加权 | `GSM8KAccuracyBrevityReward(accuracy_weight=1.0, brevity_weight=1.0)` |
| `MultiModalAccuracyReward` | 多模态答案正确性 | 无 |
| `OlympiadBenchAccuracyReward` / `OlympiadBenchFormatReward` / `OlympiadBenchQualityReward` | OlympiadBench 的正确性、格式与作答质量 | 见各页 |
| `F1Reward` / `CoTReward` / `ToolExploreReward`（`twinkle_agentic.reward`） | 自由文本答案的词级 F1、推理步骤数格式、答对且少量工具调用 | `answer_pattern`；`f1_threshold=0.5` |

用法：

```python
from twinkle.reward import MathReward

reward_fn = MathReward()
rewards = reward_fn(trajectories)
# rewards: List[float]，1.0 表示正确，0.0 表示错误
```

`MathReward` 在轨迹没有标准答案字段时用补全自身作为答案比较，不会报错。

## 自定义奖励

继承 `Reward` 并实现 `__call__`：

```python
from typing import List

from twinkle.data_format import Trajectory, ground_truth, last_assistant_text
from twinkle.reward import Reward

class CustomReward(Reward):

    def __call__(self, trajectories: List[Trajectory], **kwargs) -> List[float]:
        rewards = []
        for traj in trajectories:
            completion = last_assistant_text(traj)
            gold = ground_truth(traj)
            rewards.append(self._evaluate(completion, gold))
        return rewards

    def _evaluate(self, completion: str, gold) -> float:
        ...
```

任何 `trajectories -> List[float]` 的函数也可以直接作为奖励传给 recipe。

## 训练集成

采样器返回 `SampleResponse` 列表。先从 `response.sequences` 读取生成 token、解码并构造 `Trajectory`，标准答案写入每条轨迹的 `user_data`，再调用奖励函数；rollout 侧由 `TrajectoryUpdate.score` 统一调用打分器并把分数写回轨迹。每个 prompt 的标准答案要按生成数量重复到各条轨迹，保证奖励和优势值的顺序一致。

完整流程见 [GRPO 训练示例](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py)。

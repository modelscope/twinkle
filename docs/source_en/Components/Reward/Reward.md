# Reward

Reward scores completed trajectories one by one: the input is `List[Trajectory]`, and the output is a `List[float]` of the same length. Both the ground truth and the completion text are read from the trajectory itself and do not need to be passed separately.

## Basic interface

```python
from twinkle.reward import Reward

class Reward:

    def __call__(self, trajectories: List[Trajectory], **kwargs: Any) -> List[float]:
        ...
```

Two reading rules:

- Completion text: `twinkle.data_format.last_assistant_text(trajectory)` takes the text of the last assistant turn. A conversation that went through tool calls may have several assistant turns, and the scoring target is the turn in which the model finished.
- Ground truth: `twinkle.data_format.ground_truth(trajectory, key='ground_truth')` first reads the label column packed in `user_data`, then the flattened column of the same name. The twinkle pipeline packs `user_data`, while swift keeps the flattened column when packing rows; the same helper reads both layouts.

## Built-in rewards

| Class | Criterion | Constructor arguments |
|---|---|---|
| `MathReward` | Extracts `\boxed{...}` and compares with the ground truth | `ground_truth_key='solution'` |
| `BoxedMathAccuracyReward` | Same as above, reads `user_data.ground_truth` | None |
| `MathVerifyAccuracyReward` | Symbolic equivalence check with math-verify | `precision=6`, `try_extract_without_anchor=True`, `ground_truth_key='ground_truth'`, `tail_chars=600`, `timeout=10.0`; returns NaN on extraction failure or timeout |
| `FormatReward` | Returns 1.0 if the completion contains both `<think>...</think>` and `<answer>...</answer>`, otherwise 0.0 | None |
| `DAPOMathReward` / `DAPOMathAccuracyReward` | Correctness minus an overlong penalty | `max_response_length`, `overlong_buffer_length`, `overlong_penalty_factor=1.0`, `score_tail_chars=300` |
| `GSM8KAccuracyReward` / `GSM8KBrevityReward` / `GSM8KAccuracyBrevityReward` | GSM8K numeric answer correctness, brevity, or a weighted combination of both | `GSM8KAccuracyBrevityReward(accuracy_weight=1.0, brevity_weight=1.0)` |
| `MultiModalAccuracyReward` | Multi-modal answer correctness | None |
| `OlympiadBenchAccuracyReward` / `OlympiadBenchFormatReward` / `OlympiadBenchQualityReward` | Correctness, format, and answer quality for OlympiadBench | See each page |
| `F1Reward` / `CoTReward` / `ToolExploreReward` (`twinkle_agentic.reward`) | Word-level F1 for free-text answers, reasoning step count format, correct answers with few tool calls | `answer_pattern`; `f1_threshold=0.5` |

Usage:

```python
from twinkle.reward import MathReward

reward_fn = MathReward()
rewards = reward_fn(trajectories)
# rewards: List[float]; 1.0 for correct, 0.0 for wrong
```

When a trajectory has no ground-truth field, `MathReward` compares the completion against itself as the answer and does not raise an error.

## Custom rewards

Subclass `Reward` and implement `__call__`:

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

Any function of the form `trajectories -> List[float]` can also be passed directly to the recipe as a reward.

## Training integration

The sampler returns a list of `SampleResponse`. First read the generated tokens from `response.sequences`, decode them, and build a `Trajectory`; write the ground truth into the `user_data` of each trajectory, then call the reward function. On the rollout side, `TrajectoryUpdate.score` calls the scorer uniformly and writes the score back to the trajectory. The ground truth of each prompt must be repeated across its trajectories according to the number of generations so that the order of rewards and advantages stays consistent.

See the [GRPO training example](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py) for the complete flow.

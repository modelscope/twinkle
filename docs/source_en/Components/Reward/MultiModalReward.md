# Multi-modal reward

`MultiModalAccuracyReward` scores the answer correctness of multi-modal VQA (for example, CLEVR), where the answer may be a number, a boolean, or a short piece of text. The completion is taken as the last assistant turn of the trajectory. Symbolic checking uses `user_data.solution` (`ground_truth` if absent), and string and numeric matching use `user_data.ground_truth`.

Grading order:

1. Use math-verify to check symbolic equivalence between the whole completion and `solution`; a pass scores 1.0
2. If that fails, extract the answer from the `<answer>...</answer>` tag of the completion and match it against `ground_truth` as a case-insensitive string
3. If there is still no match, convert both sides to floats; a difference below 1e-5 scores 1.0

If none of the above holds, the score is 0.0. The first step is skipped when `math_verify` is not installed.

```python
from twinkle.reward import MultiModalAccuracyReward

reward_fn = MultiModalAccuracyReward()
rewards = reward_fn(trajectories)
# rewards: List[float]; 1.0 for correct, 0.0 for wrong
```

# OlympiadBench rewards

Three reward classes for OlympiadBench math and physics competition problems. The completion is taken as the last assistant turn of the trajectory, and the ground truth is read from `user_data.ground_truth`.

## OlympiadBenchAccuracyReward

The answer is extracted from `\boxed{...}` (nested braces and the escape `\{` are supported), the prediction and the ground truth are normalized (LaTeX forms, units, fractions), then grading is done by matching the normalized strings or by a numeric comparison with tolerance. For a single answer, the last `\boxed` is taken; when the value is close, partial credit is given as `exp(-5 * relative_error) * 0.99`. When `user_data.is_multiple_answer` is true, the multi-answer mode is used: the ground truth is split by commas outside brackets, and the score is the proportion of answers hit.

```python
from twinkle.reward import OlympiadBenchAccuracyReward

reward_fn = OlympiadBenchAccuracyReward()
rewards = reward_fn(trajectories)
# 1.0 for an exact match or a numeric match within tolerance; 0 to 0.99 as partial credit for a numerically close value; 0.0 for wrong
```

## OlympiadBenchFormatReward

The format score is the sum of three items, clamped to [0, 1]:

- Contains a `\boxed{}` answer: 0.4
- The last `\boxed{` is fewer than 200 characters from the end of the completion: 0.3
- After normalization, the whole text contains only one consistent answer: 0.3; more than two distinct answers deduct 0.3

```python
from twinkle.reward import OlympiadBenchFormatReward

reward_fn = OlympiadBenchFormatReward()
rewards = reward_fn(trajectories)
```

## OlympiadBenchQualityReward

A weighted sum of answer quality: `0.4 * reasoning + 0.3 * length + 0.3 * uniqueness`:

- Reasoning: four features at 0.25 each, capped at 1.0: at least 3 equations; at least 5 operators; logical connectives present (`所以`, `因此`, `thus`, `therefore`, etc.); within the last 500 characters, a conclusion word immediately followed by `\boxed`
- Length: 300 to 1500 characters gets the full 1.0, shorter text rises linearly, 1500 to 3000 decays by cosine to 0.5, and beyond 3000 it keeps decaying slowly
- Uniqueness: measured by the mean of the proportion of unique 50-character blocks (half-overlapping sliding window) and the proportion of unique 4-grams; the more repeated content, the lower the score. Fewer than 100 characters scores 1.0

```python
from twinkle.reward import OlympiadBenchQualityReward

reward_fn = OlympiadBenchQualityReward()
rewards = reward_fn(trajectories)
```

> The three reward classes can be used separately or added together as a composite reward for GRPO training on competition problems.

# GSM8K rewards

Four reward classes for GSM8K math problems. The ground truth is read from `user_data.ground_truth` of the trajectory, and the completion is taken as the last assistant turn.

## GSM8KAccuracyReward

The answer is extracted from at most the last 500 characters of the completion: the last `\boxed{...}` is preferred, otherwise the number after `####`. Commas and spaces are removed, then the result is compared with the ground truth (a numeric difference below 1e-5 counts as correct; when the values cannot be converted to numbers, string equality is used).

```python
from twinkle.reward import GSM8KAccuracyReward

reward_fn = GSM8KAccuracyReward()
rewards = reward_fn(trajectories)
# rewards: List[float]; 1.0 for correct, 0.0 for wrong
```

`GSM8KAccuracyReward.metric_payload(trajectories, ...)` returns aggregated metrics such as accuracy for the recipe to record.

## GSM8KBrevityReward

When the completion contains a `\boxed{}` or `####` answer, a character count not exceeding `full_reward_length` gets full marks, and the excess decays linearly to 0 over `decay_length`. A completion without an answer scores 0.

```python
reward_fn = GSM8KBrevityReward(full_reward_length=300, decay_length=3000)
```

## GSM8KAccuracyBrevityReward

A weighted sum of correctness and brevity. `components(trajectories)` returns the score lists of the two items separately, and `metric_payload` returns aggregated metrics.

```python
reward_fn = GSM8KAccuracyBrevityReward(accuracy_weight=1.0, brevity_weight=1.0)
rewards = reward_fn(trajectories)
accuracy, brevity = reward_fn.components(trajectories)
```

## GSM8KFormatReward

Returns 1.0 if the completion contains a `\boxed{...}` or `####` answer format, otherwise 0.0.

```python
reward_fn = GSM8KFormatReward()
rewards = reward_fn(trajectories)
```

## MathVerifyAccuracyReward

Uses math-verify for parsing and equivalence checking, consistent with the grading criteria of AReaL. Grading runs in a persistent subprocess with a hard timeout. When no result is returned within `timeout` seconds, parsing fails, or the subprocess raises, the reward is NaN rather than 0: NaN means the row carries no signal, the advantage estimator counts it as missing, and it does not drag down the reward of the whole group.

```python
from twinkle.reward import MathVerifyAccuracyReward

reward_fn = MathVerifyAccuracyReward(precision=6, ground_truth_key='ground_truth', tail_chars=600, timeout=10.0)
```

- precision: numeric comparison precision
- try_extract_without_anchor: whether to try extracting an intermediate quantity when the completion has no `\boxed{}` or `$...$` anchor; on by default. Completions in anchored formats are not affected
- tail_chars: only the trailing characters of the completion, up to this count, are parsed
- timeout: hard timeout in seconds for grading a single row

> In GRPO training, correctness and brevity are usually combined, for example with `GSM8KAccuracyBrevityReward`.


# F1Reward / CoTReward / ToolExploreReward

Three `Reward` classes for Agentic trajectories under `twinkle_agentic.reward`. They share the [Reward interface](Reward.md) with the rewards under `twinkle.reward`: the input is `List[Trajectory]`, and the output is a `List[float]` of the same length.

```python
from twinkle_agentic.reward import F1Reward, CoTReward, ToolExploreReward

reward = F1Reward()                                    # only \boxed{...} is recognized
reward = F1Reward(r'Answer:\s*(.+)$')                  # when there is no \boxed, use the regex and take the last match
reward = ToolExploreReward(f1_threshold=0.5)
```

## F1Reward

| Constructor argument | Meaning |
|---|---|
| `answer_pattern` | A regex string or a compiled object. The last balanced `\boxed{...}` is preferred; if there is none, the last regex match is used (the first group if the pattern has groups); if neither exists, the prediction is an empty string |

Before scoring, the same normalization is applied to the prediction and the ground truth: lowercase, remove punctuation, drop `a` / `an` / `the`, and apply Porter stemming to purely alphabetic words of length at least 4. F1 is then computed over words:

- The ground truth is read from all `('ground_truth', value)` pairs in `user_data`; with multiple ground truths, the highest F1 is taken. When there is no ground truth, only an empty prediction scores 1.0.
- If every word the prediction has beyond the ground truth is a number or a filler word (`long`, `about`, `total`, `approximately`, etc., 25 measure and approximation words in total), the score is 1.0. Likewise, if every word the ground truth has beyond the prediction is a filler word, the score is 1.0.
- Otherwise `f1 = 2pr / (p + r)`, and 0.0 when there are no words in common.

F1 gives partial credit and suits free-text answers. When exact matching is needed, use a reward such as `MathVerifyAccuracyReward`.

## CoTReward

All assistant text in the trajectory is joined with newlines, then the reasoning steps are counted. The reward format is:

- No `\boxed{`: 0.0.
- Count lines of the form `Step 1:` / `step 2.` (case-insensitive, leading whitespace ignored); with the deduplicated step count `n`, `3 <= n <= 6` scores 0.3, `n >= 7` scores 0.1, and fewer than 3 steps score 0.0.

It takes no constructor arguments. It only checks the format, not whether the answer is correct, and is usually added to a correctness reward.

## ToolExploreReward

First compute the same F1 as `F1Reward`; if it is below `f1_threshold` (default 0.5), the score is 0.0 directly. Once the threshold is met, tool usage is checked:

- Iterate over messages. For each assistant turn with `tool_calls`, check whether the consecutive `tool` messages that follow include one with non-empty content that does not start with `ERROR`; if so, the turn counts as one successful call.
- With the number of successful calls `n_success`: 0 calls → 0.0; 1 to 3 calls → 1.0; more than 3 calls → 0.5.

The goal is to reward trajectories that answer correctly with few tool calls and to discourage answering correctly after repeated tool calls. `answer_pattern` is the same as in `F1Reward`.

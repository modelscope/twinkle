# GRPOAdvantage

The advantage of GRPO (Group Relative Policy Optimization): the `num_generations` samples of the same prompt form a group, and the advantage of each sample is its reward minus the in-group mean, then normalized by `scale_rewards`.

## Usage

```python
from twinkle.advantage import GRPOAdvantage

advantage = GRPOAdvantage(num_generations=4, scale_rewards='none')
targets, summary = advantage(trajs, scores=scores, ref_out=ref)
```

To compute on scalar rewards only, use `compute_advantages`:

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 prompts × 4 samples
advantages = compute_advantages(rewards, num_generations=4, scale_rewards='none')
# Group 1 subtracts mean 0.5: [-0.5, 0.5, -0.5, 0.5]
# Group 2 subtracts mean 0.25: [0.75, -0.25, -0.25, -0.25]
```

The four values of `scale_rewards`:

- `group`: subtract the group mean, then divide by the in-group reward std; the default
- `batch`: divide by the reward std of the whole batch
- `none`: subtract the group mean only, no normalization
- `gdpo`: each reward function is first Z-scored within its group, the results are weighted by `reward_weights` and summed, then a batch Z-score is applied; requires a two-dimensional `[N, n_funcs]` reward matrix

## Notes

- When `num_generations == 1`, the group mean is the sample itself, so the advantage is always zero. In this case an all-zero result is returned with a warning; it does not degrade into baseline-free REINFORCE or batch-level normalization. Increase `num_generations` to get an effective baseline.
- Samples whose reward is NaN (for example, a grading timeout) do not take part in the group mean or std computation, and their advantage is 0.
- When `kl_in_reward=True`, the KL is first deducted from the reward as `beta * kl_values` before grouping; `kl_kind` decides how the KL is estimated, and GRPO defaults to `k3`.
- With multiple ORMs, `reward_weights` first collapses the per-function rewards into a single reward before grouping.

On the training side, call `advantage(rows, ref_out=..., scores=...)`; it returns copies of the trajectories with advantage written in, plus summary metrics. The number of generations per prompt is decided by `SamplingParams(num_samples=N)`, and each generated result is read from `sequences` of the response. Training also needs aligned labels and old-policy logprobs; passing advantages alone is not enough for correct training. See the [GRPO training example](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py) for the complete flow.

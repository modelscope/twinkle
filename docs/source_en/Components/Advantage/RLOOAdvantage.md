# RLOOAdvantage

The advantage of RLOO (Reinforcement Learning Leave-One-Out): the baseline of each sample is the mean reward of the other `K-1` samples in the group, `advantage_i = reward_i - (sum(group) - reward_i) / (K - 1)`. The sample's own reward does not enter the baseline, so the baseline is less biased than the GRPO group mean, and the effect is more visible with more samples.

## Usage

```python
from twinkle.advantage import RLOOAdvantage

advantage = RLOOAdvantage(num_generations=4, scale_rewards='none')
targets, summary = advantage(trajs, scores=scores, ref_out=ref)
```

To compute on scalar rewards only, use `compute_advantages`:

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 prompts × 4 samples
advantages = compute_advantages(rewards, num_generations=4, advantage_estimator='rloo', scale_rewards='none')
# First sample of group 1: 0.0 - mean([1.0, 0.0, 1.0]) = -0.667
```

The values of `scale_rewards` are the same as in `GRPOAdvantage`: `group`, `batch`, `none`, `gdpo`.

## Notes

- When `num_generations <= 1` or the number of rewards is not divisible by `num_generations`, a `ValueError` is raised directly; sample at least two samples per prompt.
- A sample whose reward is NaN enters no baseline and has an advantage of 0. When only one valid sample is left in a group, there are no "other samples" to average, so the baseline is NaN and is set to zero.
- `kl_in_reward` and `reward_weights` behave the same as in `GRPOAdvantage`.

On the training side, call `advantage(rows, ref_out=..., scores=...)`. The number of generations per prompt is decided by `SamplingParams(num_samples=N)`, and each generated result is read from `sequences` of the response. Training also needs aligned labels and old-policy logprobs; passing advantages alone is not enough for correct training. See the [GRPO training example](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/short_math_grpo.py) for the complete flow, replacing the advantage estimator with `RLOOAdvantage` and generating at least two samples per prompt.

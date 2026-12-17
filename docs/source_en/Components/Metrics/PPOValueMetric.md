# PPOValueMetric

`PPOValueMetric` measures how well the PPO critic (value model) fits: value mean, return mean, value clipping ratio and explained variance. It is attached to the critic model's training state, alongside `PPOValueLoss`:

```python
critic.set_loss('PPOValueLoss')
critic.add_metric(PPOValueMetric, epsilon=VALUE_CLIP)
# Pass the old values and returns together into the critic's forward
critic.forward_backward(inputs, old_values=old_values, returns=returns, advantages=advantages)
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `epsilon` | value clipping range; tokens with `|v - v_old| > epsilon` are counted as clipped, default 0.2 |
| `ignore_index` | labels that are not scored, default -100 |

## Keywords read by accumulate

| Key | Meaning |
|---|---|
| `outputs['values']` | per-token value of the current critic; skipped when missing |
| `inputs['labels']` | only positions where `!= ignore_index` are counted |
| `old_values` / `returns` | old values and returns, lists flattened by sample and sliced by microbatch row count; skipped if either is missing |
| `advantages` | optional; `train/advantage_*` is output only when passed |

## Output

| Key | Meaning |
|---|---|
| `train/value_mean` / `train/return_mean` | mean of values and of returns |
| `train/value_clip_ratio` | proportion of clipped tokens |
| `train/explained_variance` | `1 - Var(returns - values) / Var(returns)`; the closer to 1, the better the critic fits |
| `train/advantage_mean` / `train/advantage_std` | mean and standard deviation of advantages (when `advantages` is passed) |

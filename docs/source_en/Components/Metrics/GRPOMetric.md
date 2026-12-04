# GRPOMetric

`GRPOMetric` computes token-level logp, KL, clipping ratios, entropy and reconciliation with the sampler at policy update time, used to diagnose whether training is drifting from the rollout policy. It is attached to the training state:

```python
model.set_loss('GRPOLoss', epsilon=grpo_epsilon)
model.add_metric('GRPOMetric', is_training=True, epsilon=grpo_epsilon)
# Pass the rollout logp and advantages together into the training forward
model.forward_backward(inputs, old_logps=old_logps, advantages=advantages)
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `epsilon` / `epsilon_high` | lower / upper clipping bound, default 0.2; when `epsilon_high=None`, `epsilon` is used |
| `temperature` | sampling temperature. The logp at sampling time has already been divided by the temperature; it is multiplied back here to recover the T=1 logp. `logp_diff` / `approx_kl` are not affected |
| `ignore_index` | labels that are not scored, default -100 |
| `top_k_kl` | when greater than 0, records the K tokens with the highest KL (sample index, position, token id, KL, ratio, old and new logp) |

## Keywords read by accumulate

| Key | Meaning |
|---|---|
| `outputs['logps']` | per-token logp of the current policy; `outputs['entropies']` is optional |
| `inputs['labels']` | only positions where `!= ignore_index` are counted |
| `old_logps` | per-sample logp of the rollout policy (one list per sample), or a tensor with the same shape as `logps` |
| `advantages` | per-sample advantages, used to gate the clipping statistics by sign |
| `sampler_logps` | optional; logp returned by the inference engine at sampling time, used to reconcile against the logp recomputed on the training side |

`old_logps` / `advantages` / `sampler_logps` are lists flattened by sample, sliced and aligned by the row count of each microbatch; a microbatch without `labels` is skipped and the cursor is advanced.

## Output

| Key | Meaning |
|---|---|
| `train/policy_confidence` | `exp(mean_new_logp)`, the policy's mean confidence in the generated tokens |
| `train/mean_new_logp` / `train/mean_old_logp` | mean logp of the current policy / rollout policy |
| `train/n_trainable_tokens` | total number of supervised tokens |
| `train/logp_min`, `train/logp_frac_lt_5`, `train/logp_frac_lt_10` | proportion of tokens with logp below -5 / -10, used to spot abnormally low-probability tokens |
| `train/logp_diff_mean` | mean difference between new and old logp |
| `train/approx_kl` | Schulman K3 estimator `exp(d) - d - 1`, with `d = logp_new - logp_old` |
| `train/token_kl_max` / `train/token_ratio_max` | maximum per-token KL and ratio |
| `train/ratio_oob_low` / `train/ratio_oob_high` | proportion of tokens whose ratio falls outside `[1-ε, 1+ε_high]`, regardless of advantage sign |
| `train/entropy` | mean token-level entropy (when `entropies` is present) |
| `train/clip_ratio_low` / `train/clip_ratio_high` / `train/clip_ratio` | proportion of clipped tokens (requires `advantages`) |
| `train/sampler_logp_mae` / `train/sampler_logp_max_abs` | mean / maximum absolute deviation from the sampler-side logp (requires `sampler_logps`) |
| `train/sampler_token_delta` | token count on the training side minus the token count reported by the sampler; should always be 0 |
| `_high_kl_records` | list of records when `top_k_kl > 0`; the underscore prefix indicates it is not a numeric metric, and the recipe can `pop` it to handle it itself |

Keys related to old logp are output only when this `accumulate` call actually received alignable `old_logps`.

## Variants

The clipping statistics are decided by `_accumulate_clip`; the other statistics are the same as `GRPOMetric`:

| Class | Clipping statistics |
|---|---|
| `PPOMetric` | Same as `GRPOMetric`: token-level ratio, gated by advantage sign |
| `GSPOMetric` | Sequence level: the logp ratio of each sequence is geometrically averaged before the bounds are checked, gated by sequence advantage |
| `CISPOMetric` | Token-level out-of-bounds ratio without gating by advantage sign |
| `DISMetric` | Same as `CISPOMetric`, with `epsilon_high` defaulting to 5.0 (consistent with the rejection upper bound of `DISLoss`) |

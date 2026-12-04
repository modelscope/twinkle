# Policy Gradient Variants

The losses below all inherit from `GRPOLoss` and share its forward keywords (`old_logps`, `advantages`, `ref_logps`), scoring scope and KL penalty; they only change the importance weight, the per-token loss or the aggregation. For basic arguments such as `epsilon`, `beta` and `entropy_coef`, see [GRPO Loss](GRPOLoss.md).

```python
model.set_loss('GSPOLoss', epsilon=0.2)        # names are listed in twinkle.loss.torch_loss_mapping
model.set_loss(DISLoss, epsilon=0.3, epsilon_high=5.0)
```

You can also construct one directly and hand it to `set_loss` (`beta` defaults to 0, i.e. no reference KL penalty):

```python
from twinkle.loss import GSPOLoss, SAPOLoss, CISPOLoss, BNPOLoss, DRGRPOLoss

loss_fn = GSPOLoss(epsilon=0.2, beta=0.01)                       # sequence-level ratio
loss_fn = SAPOLoss(beta=0.01, tau_pos=1.0, tau_neg=1.0)          # sigmoid soft gate
loss_fn = CISPOLoss(epsilon=0.2, epsilon_high=4.0, beta=0.01)    # truncated IS weight
loss_fn = BNPOLoss(epsilon=0.2, beta=0.01)                       # normalized within the microbatch
loss_fn = DRGRPOLoss(epsilon=0.2, beta=0.01)                     # fixed denominator
model.set_loss(loss_fn)
```

## Changing the granularity of the importance weight

| Class | Meaning |
|---|---|
| `PPOLoss` | Same clipped surrogate objective as `GRPOLoss`, only the aggregation changes: `loss_agg_mode='token-mean'` (default) averages over all valid tokens; `'seq-mean-token-mean'` averages within each sequence first and then over sequences |
| `GSPOLoss` | Alias of `GRPOLoss(importance_sampling_level='sequence')`: uses the sequence-average log ratio as the ratio of the whole sequence (GSPO) |

## Changing the per-token loss

| Class | Meaning |
|---|---|
| `CISPOLoss` | CISPO: `-clamp(ratio, max=1+epsilon_high).detach() × A × logp`; the truncated importance weight serves as the weight of the policy gradient, token-level average |
| `DISLoss` | Rejection-style variant of CISPO: the weight of tokens whose ratio leaves `(1-epsilon, 1+epsilon_high)` is set to 0; the default interval is wider (0.3 / 5.0) and only clearly stale tokens are rejected; `detach_importance_weight=True` truncates the gradient by default and only allows token-level IS |
| `SAPOLoss` | Replaces hard clipping with a sigmoid soft gate: `-4/τ · σ(τ · (ratio-1)) × A`, with `tau_pos` for positive advantage and `tau_neg` for negative advantage (both default to 1) |
| `GPGLoss` | REINFORCE: `-logp × A`, with no importance ratio and no clipping |
| `DROLoss` | Direct reward optimization: `-(logp × A - 0.5 · dro_beta · (logp - old_logp)²)`, constraining the update magnitude with a quadratic penalty, without computing the reference KL |
| `GeoMeanLoss` | GMPO: pessimistic clipping of the per-token log ratio (taking the smaller of the signed log ratio and its truncated version), averaged within the sequence and then exponentiated as the sequence ratio, multiplied by the sequence-average advantage, and then averaged over sequences |
| `DPPOTVLoss` | DPPO (total variation threshold): tokens whose `|π_θ - π_old|` exceeds the threshold (reusing `epsilon_high` / `epsilon`) are masked out, and the rest use the truncated ratio × logp; `clip_ratio_c` is the upper bound of the truncated ratio |
| `DPPOKLLoss` | DPPO (binary KL threshold): same as above, but the threshold uses the binary KL `old_p·(log old_p - log p) + (1-old_p)·log((1-old_p)/(1-p))` |
| `ClipCovLoss` | Clip-Cov: among the clipped tokens, randomly picks a `clip_cov_ratio` proportion of tokens whose advantage-logp covariance falls within `(clip_cov_lb, clip_cov_ub)` and zeroes their loss |
| `KLCovLoss` | KL-Cov: adds a `ppo_kl_coef × |logp - old_logp|` penalty to the `kl_cov_ratio` proportion of tokens with the highest covariance |
| `REALLoss` | Group-level soft constraint: the score of each sequence is the mean log ratio, and a log-sum-exp soft constraint (temperature `real_tau`) is applied between the positive- and negative-advantage members within a generation group of size `num_generations`; all-positive or all-negative groups are skipped |

## Changing the normalization denominator

| Class | Meaning |
|---|---|
| `BNPOLoss` | `token_mean_scope='micro'` (default) averages over tokens within each microbatch and then weights the microbatches equally; `'global'` returns the token sum and `num_tokens`, and the model normalizes by the global token count |
| `DRGRPOLoss` | Uses the fixed denominator `batch_size × max_completion_length`; the denominator does not vary with the actual response lengths in the batch |

> `REALLoss`, `DROLoss`, `GeoMeanLoss`, `DPPOTVLoss`, `DPPOKLLoss`, `ClipCovLoss` and `KLCovLoss` override `_reduce_loss`, so the advanced control of `GRPOLoss` (dual-clip, entropy filtering, rollout correction, etc.) cannot be enabled at the same time; the combination raises an error at construction.

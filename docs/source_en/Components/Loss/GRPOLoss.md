# GRPO Loss

`GRPOLoss` is the policy gradient loss for RL training: a PPO-clipped surrogate objective over the per-token importance ratio `π_θ/π_old`, with an optional KL penalty against the reference policy and an entropy bonus. It is the base class of a family of variants such as `PPOLoss`, `GSPOLoss` and `CISPOLoss`, see [Policy Gradient Variants](Policy-Gradient-Variants.md).

```python
model.set_loss('GRPOLoss', epsilon=0.2, beta=0.0)
model.forward_backward(inputs, old_logps=old_logps, advantages=advantages, ref_logps=ref_logps)
```

## forward keywords

These are passed in by the training loop with `forward_backward`, and the loss reads them as needed:

| Key | Meaning |
|---|---|
| `outputs['logps']` | log probability of the current policy at the `labels` positions; when absent, `outputs['logits']` is gathered by the loss itself |
| `old_logps` | per-token logp of the rollout policy, as a list flattened by sample or a tensor aligned with `logps`; `None` is treated as on-policy (ratio = 1) |
| `advantages` | per-sample or per-token advantages; when `None`, a 0 that takes no part in the gradient is returned |
| `ref_logps` | per-token logp of the reference policy, used for the KL penalty when `beta > 0` |
| `rollout_logps` | logp returned by the sampling engine itself, used to correct the deviation between the training side and the sampling side |
| `truncated` | whether each sample was truncated for exceeding the length limit |
| `teacher_logps` | logp of the teacher model, used by the SDAR distillation term |
| `rollout_topk_ids` / `rollout_topk_logps` | top-k results from the sampling side, used for score centering |

## Scoring scope

Only positions with `labels != ignore_index` and `completion_mask == 1` are scored: the former means "positions that should be trained", the latter means "positions sampled by the policy itself". Tokens generated externally, such as tool call results and user turns, have labels but `completion_mask=0`; they are still trainable for SFT, but for policy gradients there is no sampling logp to compare against, so they are excluded.

## Basic arguments

| Argument | Meaning |
|---|---|
| `epsilon` / `epsilon_high` | lower clipping bound `1-ε` / upper bound `1+ε_high`, default 0.2 / same as `epsilon`; `CISPOLoss` instead truncates the IS weight at `1+ε_high` |
| `beta` | KL penalty coefficient (k3 estimator `exp(r) - r - 1`, `r = ref_logps - logps`); 0 disables it |
| `entropy_coef` | entropy bonus coefficient; `entropy_coef × H` is subtracted from the per-token loss; enabling it sets `require_entropy=True` |
| `ignore_index` | labels that are not scored, default -100 |
| `enable_sampling_replay` | enable sampling replay: requires `old_logps` and lets the forward compute `logps` itself; does not support the KL penalty or the entropy bonus, and does not accept turns with `completion_mask=0` |

The per-token loss is `-min(ratio·A, clip(ratio, 1-ε, 1+ε_high)·A)`, and on the base path the log ratio is first clamped to ±5. The default aggregation averages over tokens within each sequence and then over sequences (each sequence weighted equally, independent of length), with `num_tokens=0`. `micro_batch_scale` scales by the share of samples in the microbatch.

## Advanced control

The following arguments are all off by default; once any of them is enabled, the "configured" path is taken. It recomputes the surrogate objective and the aggregation and no longer calls the variant class's `_reduce_loss`, so using it together with variants that override `_reduce_loss` (`REALLoss`, `DROLoss`, `DPPOTVLoss`, `DPPOKLLoss`, `GeoMeanLoss`, `ClipCovLoss`, `KLCovLoss`) raises an error.

| Argument | Meaning |
|---|---|
| `importance_sampling_level` | `'token'` (default) uses per-token ratio; `'sequence'` broadcasts the sequence-average log ratio to every token (GSPO); `'sequence_token'` lets the gradient pass through the per-token logp, with the sequence weight detached and then applied per row. This argument also takes effect on the base path |
| `delta` | dual-clip: the ratio is further clamped to `max=delta`, providing a lower-bound safeguard against excessively large ratios on negative-advantage tokens |
| `top_entropy_quantile` | when less than 1, only that proportion of tokens with the highest entropy are kept for scoring |
| `log_entropy` | outputs the mean entropy through `channel_loss['entropy']` |
| `overlong_filter` | samples with `truncated=True` are not scored at all |
| `rollout_importance_sampling_mode` | use `rollout_logps` to correct the deviation between the training side and the sampling side: `'token_truncate'` / `'token_mask'` truncates / zeroes `π_old/π_rollout` at `rollout_importance_sampling_threshold`; `'sequence_truncate'` / `'sequence_mask'` works on the sequence-average ratio |
| `log_rollout_offpolicy_metrics` | outputs the mean absolute value of `old_logps - rollout_logps` through `channel_loss['rollout_log_ratio']` |
| `off_policy_sequence_mask_delta` | samples whose sequence-average `(old - logp) > δ` and whose mean advantage is negative are not scored at all |
| `loss_type='fipo'` | FIPO: the per-token loss is multiplied by a detached future-KL influence weight; `fipo_decay_rate` is the decay rate (`γ = 2^(-1/decay)`), `fipo_clip_range` / `fipo_clip_high_only` clamp the weight, and `fipo_safety_threshold` pushes the weight down to [0.8, 1] for tokens with negative advantage and an excessively large ratio |
| `sdar_loss_coef` | when greater than 0, adds the SDAR term: distillation gated by confidence from `teacher_logps` (`sdar_gate_beta`); requires `outputs['logits']` |
| `score_centering` | only allowed with `loss_type='gpg'`: corrects the deviation of the training-side score center using the sampler-side top-k (`score_centering_top_k`); requires `outputs['logits']` |

`'dapo'`, `'bnpo'` and `'dr_grpo'` for `loss_type` only make `delta`'s dual-clip take part in the computation and change nothing else; for the aggregation behavior of the corresponding variants, use those classes directly.

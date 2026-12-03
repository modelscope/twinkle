# Fused and Grouped Losses

## LigerFusedLinearCrossEntropyLoss

Fuses the final `lm_head` matmul and the cross-entropy into one Liger kernel, so the full `[B, T, V]` logits are never materialized. It is a GPU memory and bandwidth optimization for large-vocabulary models (e.g. Qwen3.5-35B-A3B, V≈151k). It is numerically consistent with `CrossEntropyLoss(reduction='sum')`.

```python
model.set_loss(LigerFusedLinearCrossEntropyLoss, reduction='sum')
```

| Argument | Meaning |
|---|---|
| `ignore_index` | labels that are not scored, default -100 |
| `reduction` | `'sum'` (default) or `'mean'`, with the same semantics as `CrossEntropyLoss` |
| `label_smoothing` | passed through to Liger, default 0 |
| `softcap` | logit softcap (as in Gemma); `None` disables it |

The contract with the model forward: it declares `fused_lm_head=True`, and under `TransformersFusedCEPatch` the forward replaces `lm_head` with an identity, so `outputs['logits']` is actually the final hidden states `[B, T, H]` and the `lm_head` module is placed in `outputs['lm_head']`; the loss takes the two and calls the fused kernel. The labels have already been shifted left by the template, so no shift is applied here. A forward that needs the real logits (`return_logits`, sampling replay) has no `outputs['lm_head']`, and the loss transparently falls back to plain CE with the same numerical result.

Any failure of the fused kernel (the backend does not support the shape, Triton compilation fails, a version mismatch, OOM inside the kernel) logs a warning once and marks the fused path invalid; afterwards logits are materialized directly with `F.linear(hidden, lm_head.weight)` and plain CE is used, with no retry. Device dispatch is left to Liger itself (CUDA Triton / Ascend backends); the loss class does no device probing.

## LigerFusedLinearGRPOLoss

The same fusion idea applied to GRPO: `lm_head` and the policy gradient loss are computed in one kernel, without materializing logits.

| Argument | Meaning |
|---|---|
| `beta` | KL penalty coefficient; 0 means no reference model is needed |
| `epsilon` / `epsilon_high` | lower / upper clipping bound |
| `temperature` | sampling temperature applied to the logits inside the kernel |
| `loss_type` | Liger's variant set: `'grpo'` (default, average within the sequence and then over the batch), `'bnpo'`, `'dr_grpo'`, `'dapo'`, `'cispo'`, `'sapo'`, `'luspo'`, `'vespo'` |
| `max_completion_length` | required when `loss_type='dr_grpo'` |
| `importance_sampling_level` | `'token'` (default) or `'sequence'` |
| `sapo_temperature_pos` / `sapo_temperature_neg` | positive / negative side temperature of the SAPO variant |
| `compiled` | compile the kernel call with `torch.compile` |
| `ignore_index` | labels that are not scored |

The failure fallback is the same as `LigerFusedLinearCrossEntropyLoss`: it falls back to the plain path of `GRPOLoss`.

## ChannelLoss

A grouped-statistics version of `CrossEntropyLoss`: the training objective is unchanged, and it additionally outputs `channel_loss = {channel: [loss_sum, token_count]}` by `inputs['channel']` (sample-level metadata; each row belongs to one channel), from which `LossMetric` produces the grouped `loss_<channel>` logs. It has no extra constructor arguments and inherits all arguments of `CrossEntropyLoss`.

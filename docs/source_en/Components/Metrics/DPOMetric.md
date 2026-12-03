# DPOMetric

`DPOMetric` computes sequence-level logp, implicit reward and preference accuracy for DPO preference training. It is attached alongside `DPOLoss`:

```python
from twinkle.metric import DPOMetric

model.add_metric('DPOMetric', beta=dpo_beta)
# Run the reference model (LoRA disabled) first, then pass the result into the training forward
ref_outputs = model.forward_only(inputs=dpo_batch, disable_lora=True)
model.forward_backward(inputs=dpo_batch, ref_outputs=ref_outputs.result)   # or ref_logps=
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `beta` | the β of DPO; implicit reward = β × (policy logp − reference logp), default 0.1 |
| `ignore_index` | labels that are not scored, default -100 |
| `device_mesh` / `process_group` | Used for aggregation across the DP group, see [Building Metrics](Building-Metrics.md) |

## Keywords read by accumulate

| Key | Meaning |
|---|---|
| `outputs['logps']` | per-token logp of the policy model, `[batch, seq_len]`; a microbatch list is padded first and then stacked |
| `inputs['labels']` | summed only at positions where `!= ignore_index` to obtain the sequence-level logp |
| `ref_logps` / `ref_outputs['logps']` | per-token logp of the reference model; provide one of the two. When absent, the reward-related keys are not output |

The batch must be interleaved as `[chosen_1, rejected_1, chosen_2, rejected_2, ...]`; an odd batch size raises an error. `[0::2]` picks chosen and `[1::2]` picks rejected.

## Output

| Key | Meaning |
|---|---|
| `logps/chosen` / `logps/rejected` | mean sequence-level logp of the policy model |
| `logps/ref_chosen` / `logps/ref_rejected` | mean sequence-level logp of the reference model |
| `rewards/chosen` / `rewards/rejected` | mean implicit reward |
| `rewards/margins` | mean of chosen reward − rejected reward |
| `rewards/accuracies` | proportion of sample pairs with margin > 0 |

> Statistics from each DP rank are summed first and then averaged (`gather_results`), consistent with single-GPU training results.

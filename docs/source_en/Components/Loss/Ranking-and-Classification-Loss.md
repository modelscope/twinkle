# Ranking and Classification Losses

Losses for scoring heads (reranker, sequence classification, reward model, PPO critic). On the model side, `task_type` decides what the forward produces (see [Task Processor](../Task%20Processor/InputProcessor.md)), and the loss reads the corresponding output key.

## PointwiseRerankerLoss

Each (query, document) pair gets an independent binary relevance judgment: the score in `outputs` and `inputs['labels']` (0/1) go through `BCEWithLogitsLoss`. Candidates have no relation to each other, and what is learned is a calibratable absolute score. No constructor arguments.

## ListwiseRerankerLoss

Softmax cross-entropy within each query's candidate list: pick the positive out of the negatives. The batch is the concatenation of the query groups, each starting with one positive followed by its negatives; `inputs['labels']` looks like `[1, 0, 0, 0, 1, 0, ...]`, with each `1` starting a new group. Only the relative order within a group is trained, so the absolute scores may drift.

| Argument | Meaning |
|---|---|
| `temperature` | logits are divided by this before softmax; below 1 the distribution gets sharper and presses harder on the top-ranked negatives, default 1.0 |
| `min_group_size` | groups with fewer candidates than this are skipped, default 2 (a group with only the positive has no ranking signal, and the softmax is always 1) |

## SeqClsLoss

Sequence classification, dispatched to one of three objectives by `problem_type`, numerically consistent with HF `*ForSequenceClassification`:

| Argument | Meaning |
|---|---|
| `problem_type` | required, not inferred: `'regression'` (MSE), `'single_label_classification'` (cross-entropy), `'multi_label_classification'` (BCE-with-logits) |
| `num_labels` | number of classes / regression output dimension |

## RewardLoss

Pairwise Bradley-Terry loss for reward models: the batch is interleaved as chosen/rejected, `outputs['logits']` is the scalar score of each entry (`[B, 1]` is flattened), and the loss is `-log σ(r_chosen - r_rejected)`.

| Argument | Meaning |
|---|---|
| `center_rewards_coefficient` | when greater than 0, adds `coef × mean((r_chosen + r_rejected)²)`, constraining the reward magnitude around 0. A reward model is defined only up to an additive constant, so without this term the scores drift; default 0 disables it |

## PPOValueLoss

Clipped value loss for the PPO critic, scored only on response tokens:

`0.5 × max((v - returns)², (clip(v, v_old ± cliprange_value) - returns)²)`, then multiplied by `vf_coef`.

| Argument | Meaning |
|---|---|
| `cliprange_value` | maximum shift of the value relative to its estimate at rollout time, default 0.2 |
| `vf_coef` | weight of the value objective, default 1.0 |
| `ignore_index` | labels that are not scored, default -100 |

forward keywords: `outputs['values']`, `old_values` and `returns` must all be provided (the latter two as lists flattened by sample or aligned tensors); a missing one raises an error. See [PPOValueMetric](../Metrics/PPOValueMetric.md) for the companion metric.

# Top-K + Tail KL for GKD

## Motivation

GKD currently renormalizes both distributions over the teacher's top-K tokens. This preserves their relative probabilities but discards how much probability each model assigns to the selected set.

For K = 1, suppose the teacher assigns 80% probability to its top token and the student assigns 40% to that same token.

| Method | Teacher | Student | Forward KL (nats) |
| --- | --- | --- | --- |
| Top-K only | [1] | [1] | 0 |
| Top-K + Tail | [0.8, 0.2] | [0.4, 0.6] | 0.3348 |

## Proposed behavior

Add an optional `add_tail` flag to `GKDLoss`. At each valid position, use the teacher's top-K token IDs for both models.

1. Keep each selected token's probability from the full vocabulary distribution.
2. For each model, group all remaining tokens into a single tail category. Its probability is one minus the sum of that model's selected probabilities.
3. Compute forward KL from the teacher to the student over these K + 1 categories.

The loss captures the total tail probability without distinguishing individual tokens within the tail. When K covers the entire vocabulary, omit the tail and compute full-vocabulary forward KL.

## Scope

The initial proposal assumes a shared vocabulary and full-vocabulary normalization. It targets forward KL with `beta=0`, `temperature=1`, and `sft_alpha=0`.

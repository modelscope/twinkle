# InfoNCE Loss

`InfonceLoss` implements the contrastive learning loss with in-batch negatives and optional cross-rank aggregation, used for embedding / retrieval model training.

## Usage

```python
from twinkle.loss import InfonceLoss

loss_fn = InfonceLoss(
    temperature=0.1,
    use_batch=True,           # enable in-batch negatives
    hard_negatives=7,         # fix the number of negatives per sample
    mask_fake_negative=True,  # mask fake negatives
    fake_neg_margin=0.1,      # threshold for detecting fake negatives
)

model.set_loss(loss_fn)
```

## Input format

Each sample is laid out as `anchor(1) + positive(1) + negatives(n)`. `inputs['labels']` is a one-dimensional mask, with `1` marking the start of each group.

```
embeddings: [a0, p0, n0_1, n0_2, a1, p1, n1_1, n1_2, ...]
labels:     [ 1,  0,    0,    0,  1,  0,    0,    0, ...]
```

## Arguments

| Argument | Type | Default | Description |
|:-----|:-----|:-------|:-----|
| `temperature` | float | 0.1 | similarity scaling factor |
| `use_batch` | bool | True | use cross-sample in-batch negatives |
| `hard_negatives` | int | None | fixed number of negatives per sample (truncation / upsampling)|
| `mask_fake_negative` | bool | False | mask logits higher than positive + margin |
| `fake_neg_margin` | float | 0.1 | fake-negative masking threshold |
| `include_qq` | bool | False | add the query-query similarity block |
| `include_dd` | bool | False | add the doc-doc similarity block |
| `process_group` | group | None | process group for all-gather; `None` uses the default group |
| `mrl_dims` | dict | None | Matryoshka multi-prefix training, `{dimension: weight}`, see [Embedding Loss Variants](Embedding-Loss-Variants.md) |

## Cross-rank aggregation

When `use_batch=True` and distributed training is active, embeddings are gathered from all DP ranks to maximize in-batch negative diversity. Only the local shard keeps gradients. The negative pool covers the current microbatch and its DP peers, not other microbatches within the gradient accumulation window.

## Similarity blocks

The loss supports three similarity blocks, providing a complete contrastive learning signal:

- **Q→D (default)**: Query to all Documents — the main contrastive signal
- **Q→Q** (`include_qq=True`): Query to all other Queries — prevents query collapse
- **D→D** (`include_dd=True`): Document to all other Documents — Qwen3-Embedding style

## Example: embedding training

```python
from twinkle.loss import InfonceLoss
from twinkle.metric import EmbeddingMetric

# Configure the embedding model
model.set_loss(InfonceLoss(temperature=0.05, use_batch=True, include_qq=True))
model.add_metric(EmbeddingMetric)

# Training loop
for batch in dataloader:
    model.forward_backward(inputs=batch)
    model.clip_grad_and_step()
```

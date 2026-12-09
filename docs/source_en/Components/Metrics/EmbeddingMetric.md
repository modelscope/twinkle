# EmbeddingMetric

`EmbeddingMetric` measures embedding quality during contrastive learning (`InfonceLoss`) training: the cosine similarity between anchors and their positive samples, and the similarity between anchors and the positive samples of other items in the batch.

```python
from twinkle.metric import EmbeddingMetric

model.set_loss('InfonceLoss')
model.add_metric(EmbeddingMetric, is_training=True)
```

## Data layout

It reuses the sample layout of `InfonceLoss`: rows in the batch with non-zero `labels` are anchors, and the row immediately after each anchor is its positive sample. `outputs['embeddings']` (or `outputs['logits']` if absent) holds the sentence vectors; for a three-dimensional tensor the first position is taken.

On multiple GPUs, the vectors and `labels` of each rank are first `all_gather`'ed on the `process_group` (padded to the maximum row count and then trimmed back), so that anchors can be compared against the positive samples of the entire global batch, matching the global negative-sample scope of the loss.

## Output

| Key | Meaning |
|---|---|
| `pos_sim` | mean cosine similarity between anchors and positive samples |
| `pos_sim_min` / `pos_sim_max` | minimum / maximum within the accumulation window |
| `neg_sim` | mean dot-product similarity between anchors and the positive samples of other samples; not output when the global batch has only one pair |
| `loss` | `outputs['loss']` averaged over microbatches |
| `grad_norm` | most recent gradient norm passed through by the training loop |

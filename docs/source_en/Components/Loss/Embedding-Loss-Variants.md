# Embedding Loss Variants

All sentence-embedding training losses inherit from `EmbeddingLoss` and take `outputs['embeddings']` as input (or `outputs['logits']` if absent; for a three-dimensional tensor the first position is taken as the pooling). The main loss with in-batch negatives and cross-rank aggregation is the [InfoNCE Loss](InfoNCELoss.md).

## Matryoshka (MRL)

`mrl_dims` is `{dimension: weight}`: several nested prefixes of the embedding are trained at the same time, the loss is computed per prefix and then weighted and summed, and a single checkpoint can be truncated to a smaller dimension at serving time. When not passed or empty, the plain single-pass path is used. `CosineSimilarityLoss` does not support MRL (the regression target is an absolute similarity, which truncating the prefix does not preserve); passing it in raises an error.

## CosineSimilarityLoss

Regresses the cosine similarity of a sentence pair to a continuous label. Embeddings are interleaved as `[s1_0, s2_0, s1_1, s2_1, ...]`, and `inputs['labels']` holds one score per pair (`B/2` of them, not `B`).

## ContrastiveLoss

Pulls similar pairs closer and pushes dissimilar pairs apart beyond a margin. `inputs['labels']` holds one binary flag per pair (1 = similar); a dissimilar pair contributes loss only while its distance is still below `margin` (hinge), which avoids pushing negatives away without bound.

| Argument | Meaning |
|---|---|
| `margin` | the loss of a dissimilar pair only reaches zero once its distance exceeds this value, default 0.5 |
| `distance_metric` | `'cosine'` (default), `'euclidean'`, `'manhattan'`, or a custom `(x, y) -> distances` callable |
| `mrl_dims` | see above |

## OnlineContrastiveLoss

Keeps only the hard pairs within the batch: a positive pair takes part in the loss only if it is farther from its positive than from the nearest negative, and a negative pair only if it is closer to its negative than to the farthest positive; easy pairs that are already correctly ordered contribute no gradient. Hard-pair selection is done independently within each microbatch; when either side has fewer than two pairs, it degrades to the mean of that side. The arguments are the same as `ContrastiveLoss`.

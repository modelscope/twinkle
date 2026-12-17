# Cross-Entropy

`CrossEntropyLoss` is the default loss for SFT and pretraining: at every supervised position it takes the log probability of the target token, negates it, and averages or sums over tokens.

```python
from twinkle.loss import CrossEntropyLoss

model.set_loss(CrossEntropyLoss, reduction='sum', label_smoothing=0.0)
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `ignore_index` | labels that are not scored, default -100 |
| `reduction` | `'mean'` (default) averages over valid tokens, with `num_tokens=0`; `'sum'` sums over valid tokens and sets `num_tokens`, which the model normalizes by the global token count into a per-token average |
| `dft` | enable DFT weighting (arxiv 2508.05629): the per-token loss is multiplied by the current probability p (detached), i.e. `-p·log p` |
| `probability_weight` | `None` or `'p_one_minus_p'`: the per-token loss is multiplied by `p(1-p)`, emphasizing positions where the model is uncertain |
| `label_smoothing` | same as the argument of the same name in `F.cross_entropy`, mixing in a uniform term; it needs the full-vocabulary distribution, so enabling it sets `require_logits=True` |

## Computation

By default the forward only produces `outputs['logps']` (the log probability of the target token, without materializing the full vocabulary) and the loss uses it directly; when `label_smoothing` is enabled, it switches to `outputs['logits']` and does its own `log_softmax`. If the forward only provided pre-gathered logps while `label_smoothing` is enabled, an error is raised.

Positions where `labels == ignore_index` are not counted in the denominator. When `inputs['loss_scale']` is present (per-token weights aligned with `labels`, see [Loss Scale](../Loss%20Scale/LossScale.md)), it is multiplied into the per-token loss; a mismatch in the number of elements raises an error. `ChannelLoss` additionally outputs grouped `[loss_sum, token_count]` by `inputs['channel']` on top of this, with the same objective.

> What the model attaches by default is `CrossEntropyLoss(reduction='sum')`: with gradient accumulation it is normalized by the global token count, so differing token counts across microbatches do not change the result. When a large-vocabulary model is tight on GPU memory, use `ChunkedCrossEntropyLoss` (chunked along the token dimension) or `LigerFusedLinearCrossEntropyLoss` (fused lm_head).

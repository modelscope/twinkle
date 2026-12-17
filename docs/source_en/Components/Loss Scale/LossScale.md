# Loss Scale

A loss scale is a weight field `loss_scale` in the encoded batch aligned token by token with `labels`: each token's loss is first multiplied by the corresponding weight, then summed and normalized by the mask. It is used to give different tokens within the same sequence different loss weights, for example to train only the model-generated actions and replies in a tool trajectory, or to down-weight certain segments.

```python
from twinkle.loss import CrossEntropyLoss

loss = CrossEntropyLoss()
out = loss(inputs, outputs)                    # LossOutput(loss, num_tokens)
labels, per_token, mask = loss.get_per_token_loss(inputs, outputs)  # per-token loss, already multiplied by loss_scale

# the number of elements in inputs['loss_scale'] must match labels, otherwise an error is raised
```

`loss_scale` is written into `InputFeature` by the template at encoding time, one float per token; when it is not written, the loss applies no scaling. Taking `CrossEntropyLoss` as an example, the per-token loss is computed in this order: take `logps`, adjust by `label_smoothing`, `dft` and `probability_weight`, multiply by `loss_scale`, and finally build the mask from `ignore_index` and reduce.

- `reduction='sum'`: returns `(per_token * mask).sum()` and the number of valid tokens `num_tokens`; the training side accumulates across micro-batches and then normalizes by the total token count.
- Other reductions: return the mean loss normalized by the number of valid tokens in this batch, with `num_tokens=0`.

A custom loss that needs the same per-token weighting can read `inputs.get('loss_scale')` the same way and `reshape_as` it onto the per-token loss.

> LossScale is used internally in the model training pipeline. It is applied automatically when you use `model.forward_backward()`.

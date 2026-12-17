# MSE Loss

`MSELoss` computes the mean squared error element by element between `outputs['logits']` and `inputs['labels']`, used for regression-style tasks (numeric targets). It declares `require_logits=True`, and the microbatch loss is scaled by the share of samples.

```python
from twinkle.loss import MSELoss

model.set_loss(MSELoss)
```

It has no constructor arguments; `torch.nn.MSELoss()` averages over all elements by default, does not handle `ignore_index`, and `labels` must have the same shape as `logits`.

> For regression targets in sequence classification tasks, use `SeqClsLoss(problem_type='regression')`, which follows HF's head and numeric conventions.

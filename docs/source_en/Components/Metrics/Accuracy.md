# Accuracy

`Accuracy` computes token-level accuracy during training or evaluation: `outputs['logits']` is argmax'ed at every supervised position and compared with `inputs['labels']`.

```python
from twinkle.metric import Accuracy
from twinkle.data_format import InputFeature, ModelOutput
metric = Accuracy(device_mesh=..., process_group=..., strategy='token')
metric.accumulate(InputFeature(labels=...), ModelOutput(logits=...))
...
_metric = metric.calculate()
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `strategy` | `'token'` (default) scores every supervised position independently; `'seq'` treats one row as one sample, counted as correct only when every supervised token in that row is correct; rows with no supervised token are not counted |
| `device_mesh` / `process_group` | Used for aggregation across the DP group, see [Building Metrics](Building-Metrics.md) |

## Scope

Only positions with `labels != -100` that fall inside `completion_mask` are counted in the denominator, the same supervised scope as the loss; when `completion_mask` is present the intersection of the two is used. When the lengths of `labels` and `logits` differ, they are right-aligned to the length of `logits`.

The `accumulate` call is skipped outright in the following cases: `labels` or `logits` is missing (pairwise targets, pooling heads and the fused linear CE forward do not produce `logits`); `labels` is floating point (regression / value targets, where argmax is meaningless).

## Output

| Key | Meaning |
|---|---|
| `accuracy` | correct / total, as a string with two decimal places |
| `correct_tokens` / `total_tokens` | correct and total counts when `strategy='token'` |
| `correct_sequences` / `total_sequences` | correct and total counts when `strategy='seq'` |

Returns `{}` when the total is 0. `TransformersModel(acc_strategy='seq')` switches the default metric's strategy to sequence level.

> `Accuracy` does not accept `List[InputFeature]` (the Megatron path).

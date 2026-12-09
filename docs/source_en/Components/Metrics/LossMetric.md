# LossMetric

`LossMetric` summarizes loss, gradient norm and the number of trainable tokens. It is the model's default built-in metric (one each for the training and evaluation states).

```python
from twinkle.metric import LossMetric
from twinkle.data_format import InputFeature, ModelOutput
metric = LossMetric(device_mesh=..., process_group=..., is_training=True)
metric.accumulate(InputFeature(labels=...), ModelOutput(loss=...), grad_norm=...)
...
_metric = metric.calculate()
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `is_training` | default `True`. When `False` (for evaluation), `train/n_trainable_tokens` is not output, so that evaluation token counts do not get mixed into training keys |
| `device_mesh` / `process_group` | Used for aggregation across the DP group, see [Building Metrics](Building-Metrics.md) |

## accumulate

Skipped when `outputs` has no `loss`. When `loss_reduction` (passed through by the training loop) is `'sum'`, the token count is taken from `outputs['num_tokens']`, falling back to the number of positions with `labels >= 0` if absent; other reductions only accumulate the loss and the microbatch count. `grad_norm` is passed through by the training loop and overwrites the previous value when not `None`. `outputs['channel_loss']` (`{channel: [loss_sum, token_count]}`, produced by `ChannelLoss`) is summed per channel.

## Output

| Key | Meaning |
|---|---|
| `loss` | averaged over tokens when the token count is available, otherwise over microbatches; a string with five decimal places |
| `grad_norm` | maximum of the most recent `grad_norm` across ranks; not output when no rank has passed one |
| `train/n_trainable_tokens` | global number of trainable tokens, only when `is_training=True` |
| `loss_<channel>` | token-averaged loss grouped by `inputs['channel']`, one key per channel |

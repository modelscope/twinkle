# Chunked Linear Cross-Entropy

`ChunkedLinearCrossEntropyLoss` is for Transformers causal language models with
a standard linear output head (`lm_head`). Unlike [chunked cross-entropy](ChunkedCrossEntropy.md),
which chunks the computation over existing logits, it also chunks the output
projection along the token dimension. This avoids generating a full
token-by-vocabulary logits tensor for the entire batch at once.

```python
from twinkle.loss import ChunkedLinearCrossEntropyLoss

model.set_loss(ChunkedLinearCrossEntropyLoss, chunk_size=1024, reduction='sum')
```

## Constructor Parameters

| Parameter | Description |
|---|---|
| `chunk_size` | Maximum number of tokens projected per chunk. Defaults to `1024` and must be a positive integer. Smaller chunks save memory but require more projection calls. |
| `ignore_index` | Additional label ID to ignore besides `-100`. Defaults to `-100`. |
| `reduction` | `'sum'` (default) returns the summed loss and valid-token count for training normalization. `'mean'` averages over valid tokens. |
| `label_smoothing` | Label smoothing factor in `[0, 1]`. Defaults to `0.0`. |
| `softcap` | Applies a tanh cap to logits before cross-entropy. Defaults to `None`; when set, it must be positive. Do not set it if the model already caps logits. |
| `skip_ignored_tokens` | Whether the fused path skips projecting ignored tokens. Defaults to `True`. |

DFT (`dft`) is not supported. `loss_scale` weights each token's loss without
changing the denominator of the mean.

## Computation

The loss declares `require_logits=True`, `require_logps=False`, and
`fused_lm_head=True`. On the fused path, the model passes hidden states and the
output head to the loss. The forward pass projects tokens and accumulates the
loss in chunks, and the backward pass recomputes each chunk's logits. A
trainable head still needs a full weight-gradient accumulator; a frozen head
does not. Sequence parallelism gathers hidden states rather than vocabulary
logits on this path. `Accuracy` does not accumulate because full logits are
not available.

When the caller requests `logits`, `logps`, `entropies`, or `values`, or enables
sampling replay, the model uses its ordinary forward pass and produces full
logits. The loss computes cross-entropy directly from those logits, so this
path does not save projection memory.

The fused path only supports models that leave logits unchanged after the
output head. It raises `ValueError` if `final_logit_softcapping`,
`logits_scaling`, or `logit_scale` in the model's `config` or `text_config` is
neither `None` nor `1`. Use `CrossEntropyLoss` for these models. The fused path
supports only first-order gradients. It does not support LoRA applied directly
to the output head, custom output-head computations, or a trainable ZeRO-3
output head.

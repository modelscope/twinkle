# ChunkedLinearCrossEntropyLoss

Use `ChunkedLinearCrossEntropyLoss` to train a Transformers causal LM with a
standard linear output head when the full token-by-vocabulary logits tensor is
too large. It uses pure PyTorch operations and does not require Liger.

## Usage

Both passing a loss instance (the same style as `ChunkedCrossEntropyLoss`) and
passing the class name or registry key (`chunked_linear_cross_entropy`) with
keyword arguments work with `model.set_loss` and the Transformers client:

```python
from twinkle.loss import ChunkedLinearCrossEntropyLoss

# Option 1: pass an instance
model.set_loss(ChunkedLinearCrossEntropyLoss(chunk_size=1024, reduction="sum"))

# Option 2: pass the class name or registry key with keyword arguments
model.set_loss("ChunkedLinearCrossEntropyLoss", chunk_size=1024, reduction="sum")
# or: model.set_loss("chunked_linear_cross_entropy", chunk_size=1024, reduction="sum")

result = model.forward_backward(inputs=batch, task="causal_lm")
```

No special task flag is needed.

## Difference from `ChunkedCrossEntropyLoss`

- `ChunkedCrossEntropyLoss` takes already-materialized `[batch * seq_len, vocab_size]`
  `logits` from the model and chunks the `log_softmax` / loss computation along
  the token dimension. Full `logits` and `grad_logits` tensors are still allocated.
- `ChunkedLinearCrossEntropyLoss` sets `fused_lm_head = True`, so on the
  Transformers `causal_lm` path it receives `hidden_states` and the `lm_head`
  module directly, projecting at most `chunk_size` token rows at a time and
  recomputing each chunk during backward without ever materializing full-sequence
  vocabulary logits.
- Note that `ChunkedLinearCrossEntropyLoss` defaults to `chunk_size=1024` and
  `reduction="sum"`, whereas `ChunkedCrossEntropyLoss` requires `chunk_size` and
  defaults to `reduction="mean"`. `ChunkedLinearCrossEntropyLoss` does not support
  `dft`, and skips `Accuracy` metric accumulation when `lm_head` is fused
  (since full logits are not materialized).

## Parameters

- `chunk_size` (`int`, default: `1024`): Maximum number of token rows projected
  per chunk. Lower `chunk_size` to save memory at the cost of more projection
  calls.
- `ignore_index` (`int`, default: `-100`): Additional label ID to ignore
  besides `-100`.
- `reduction` (`str`, default: `"sum"`): `"sum"` returns the summed loss and
  valid-token count for Twinkle's training normalization; `"mean"` returns a
  valid-token mean.
- `label_smoothing` (`float`, default: `0.0`): Label smoothing factor in `[0, 1]`.
- `softcap` (`float | None`, default: `None`): Optional positive tanh cap
  applied to logits entering this loss. Do not set it when the model already
  applies a logits cap.
- `skip_ignored_tokens` (`bool`, default: `True`): Skip projecting rows whose
  labels are `-100` or `ignore_index`.

## Behavior and Limitations

- A trainable head still needs a full weight-gradient accumulator; a frozen head
  does not.
- Labels are already shifted by Twinkle templates. The loss ignores `-100`
  (Twinkle's pad/mask value) and the configured `ignore_index`.
- `loss_scale` multiplies each token loss without changing the denominator.
- The fused path assumes the model passes the linear head output through
  unchanged. A model whose config sets `final_logit_softcapping`,
  `logits_scaling` or `logit_scale` (Gemma, Granite, Cohere and similar)
  transforms logits after the head, so the forward raises `ValueError` instead
  of computing a wrong loss. Use `CrossEntropyLoss` for those models.
- Requests for real logits or channels that depend on them (`logits`, `logps`,
  `entropies`, `values`, or sampling replay) use the ordinary materialized
  forward and do not get the memory savings. Sequence parallelism continues to
  gather the loss inputs, but on the fused path it gathers hidden states, not
  vocabulary logits.
- The fused path uses the head's weight dtype for projection and supports
  first-order gradients. It is not intended for LoRA or other custom computation
  **on the output head itself**. A trainable ZeRO-3 output head is unsupported.

See the [implementation](../../../../src/twinkle/loss/chunked_linear_cross_entropy.py)
for the full constructor.

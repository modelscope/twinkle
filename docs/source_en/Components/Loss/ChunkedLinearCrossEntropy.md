# ChunkedLinearCrossEntropyLoss

Use `ChunkedLinearCrossEntropyLoss` to train a Transformers causal LM with a
standard linear output head when the full token-by-vocabulary logits tensor is
too large. It uses PyTorch operations and does not require Liger.

```python
model.set_loss("ChunkedLinearCrossEntropyLoss", chunk_size=1024, reduction="sum")
result = model.forward_backward(inputs=batch, task="causal_lm")
```

Use the same class name and keyword arguments with the Transformers client's
`set_loss`. `chunked_linear_cross_entropy` is the loss registry key. No special
task flag is needed.

The loss projects at most `chunk_size` token rows at a time and recomputes each
chunk during backward instead of retaining its logits. Lower `chunk_size` to
save memory at the cost of more projection calls. A trainable head still needs
a full weight-gradient accumulator; a frozen head does not.

- Labels are already shifted by Twinkle templates. The loss ignores `-100`
  (Twinkle's pad/mask value) and the configured `ignore_index`, and skips
  projecting those rows by default (`skip_ignored_tokens=True`).
- `loss_scale` multiplies each token loss without changing the denominator.
  `sum` returns the summed loss and valid-token count for Twinkle's training
  normalization; `mean` returns a valid-token mean.
- `label_smoothing` defaults to `0.0`; optional `softcap` applies a tanh cap
  to the logits entering this loss. Do not set it when the model already applies
  a logits cap. The fused path assumes the model passes the linear head output
  through unchanged.
- Requests for real logits or channels that depend on them (including sampling
  replay) use the ordinary materialized forward and do not get the memory
  savings. Sequence parallelism continues to gather the loss inputs, but on the
  fused path it gathers hidden states, not vocabulary logits.
- The fused path uses the head's weight dtype for projection and supports
  first-order gradients. It is not intended for LoRA or other custom computation
  **on the output head itself**. A trainable ZeRO-3 output head is unsupported.

See the [implementation](../../../../src/twinkle/loss/chunked_linear_cross_entropy.py)
for the full constructor.

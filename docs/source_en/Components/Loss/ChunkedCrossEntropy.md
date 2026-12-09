# Chunked Cross-Entropy

`ChunkedCrossEntropyLoss` is numerically identical to `CrossEntropyLoss`; it only computes the `log_softmax` of `[token count, vocab]` in chunks along the token dimension, materializing one chunk of the probability tensor at a time. It is meant for large-vocabulary models that run out of GPU memory because of the full-block softmax intermediates of the logits.

```python
from twinkle.loss import ChunkedCrossEntropyLoss

model.set_loss(ChunkedCrossEntropyLoss, chunk_size=1024, reduction='sum')
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `chunk_size` | number of tokens (rows of the logits) processed per chunk; must be positive. It only affects GPU memory and throughput, not the result |
| `ignore_index` | labels that are not scored, default -100 |
| `reduction` | `'mean'` (default) or `'sum'`, with the same semantics as `CrossEntropyLoss`; `'none'` is not supported |
| `dft` | enable DFT weighting `-p·log p`; the weight is detached |

`chunk_size` must be passed explicitly; it has no default.

## Computation

It declares `require_logits=True` and `require_logps=False`: it needs the full logits to chunk them itself, and does not want the upstream to gather logps beforehand (that step has already paid the full-vocabulary softmax memory that this loss is meant to save). The computation lives in a custom `autograd.Function`: the forward accumulates the loss chunk by chunk (accumulated in fp32, to avoid losing precision when summing over many tokens in bf16), and the backward allocates one `grad_logits` chunk at a time to write gradients into; the input `logits` is not modified. `ctx.save_for_backward` lets the saved tensors be released with the computation graph, and a second backward with `retain_graph=True` still works.

If `outputs['logps']` already exists, chunking is pointless and the loss degrades to the same formula as `CrossEntropyLoss`.

# Building a Loss

A loss (`twinkle.loss.Loss`) turns the inputs and outputs of the model forward into a scalar that is handed to `backward`. It is a class with `__call__` rather than a function, because besides computing the loss it must also tell the model which fields the forward needs to produce and how to scale across microbatches.

## Base class

```python
class Loss:
    require_logits = False    # needs outputs['logits'] (full vocabulary)
    require_entropy = False   # needs outputs['entropies']
    require_logps = True      # needs outputs['logps'] (log probability of the target token at each position)
    require_values = False    # needs outputs['values']
    fused_lm_head = False     # computed in a fused way from lm_head + hidden states, without materializing logits (Liger fused loss)

    def __call__(self, inputs: InputFeature, outputs: ModelOutput, **kwargs) -> LossOutput: ...
    def validate_inputs(self, inputs, **kwargs) -> None: ...        # validate the batch before forward; raise directly if invalid
    def micro_batch_scale(self, inputs, indices) -> float: ...      # what to multiply this microbatch's loss by
    def micro_batch_kwargs(self, kwargs, indices, batch_size): ... # slice the sample-aligned kwargs to the same microbatch
    def batch_normalizer(self, inputs): ...                         # normalization denominator of the whole batch; None means mean reduction
```

The forward decides what to compute from `require_*`: by default it only gathers the logps of the target tokens and does not materialize the full-vocabulary logits (saving GPU memory); logits are produced only when `require_logits=True`. `require_entropy` is used for the entropy bonus or entropy filtering.

`__call__` returns a `LossOutput` with three keys: `loss` (scalar), `num_tokens` (the number of valid tokens when `reduction='sum'`, used to normalize the gradient into a per-token average), and `channel_loss` (optional, `{channel: [loss_sum, token_count]}`, used by `LossMetric` for grouped statistics).

## Attaching to a model

```python
model.set_loss('GRPOLoss', epsilon=0.2)          # by name
model.set_loss(GRPOLoss, epsilon=0.2)             # pass the class
model.set_loss(GRPOLoss(epsilon=0.2))              # pass an instance
model.set_loss('ms://my_group/my_loss')            # plugin on the Hub, see Plugin
model.set_loss(GKDLoss, loss_key='distill', beta=0.5)   # register by key when using multiple losses
```

Names come from `twinkle.loss.torch_loss_mapping`, and extra keyword arguments are passed to the constructor. A `set_loss` call without `loss_key` sets the main loss and clears the other losses previously registered by key; `adapter_name` specifies which optimizer group to attach to.

## Normalization under gradient accumulation

`forward_backward` splits one batch into several microbatches, and each microbatch computes the loss once and runs backward, so the loss must tell the model how to stitch the microbatch losses back into the batch loss:

- `reduction='sum'`: the loss returns the token sum and `num_tokens`. `batch_normalizer` returns the number of valid tokens in the whole batch, the model all_reduces it over the DP group to get the global token count, and each microbatch's loss is scaled by `loss_weight × dp_world_size / global token count`; after the gradients are accumulated the result equals the global per-token average. `micro_batch_scale` returns 1.
- `reduction='mean'`: the loss returns the mean over this microbatch, `num_tokens=0`, and `batch_normalizer` returns `None`. `micro_batch_scale` returns the proportion of this microbatch's token count in the whole batch, so stitched together it is still a token-weighted average.
- For losses that do not support splitting into microbatches, `micro_batch_scale` raises `NotImplementedError` by default.

These hooks work together with `micro_batch_kwargs`: sample-aligned forward keyword arguments such as `old_logps` and `advantages` are sliced into the same microbatch along with the samples, while scalar control values are not sliced.

## Stacking multiple losses

When one forward optimizes several objectives (e.g. main loss + distillation term), register them by key first:

```python
model.set_loss(GRPOLoss, epsilon=0.2)
model.set_loss(GKDLoss, loss_key='distill', beta=0.5)
model.forward_backward(inputs, loss_key='distill', loss_weight=0.1, finalize_gradients=False, **kw)
model.forward_backward(inputs, loss_weight=1.0, finalize_gradients=True, **kw)   # the main loss finishes
```

The call with `finalize_gradients=False` only accumulates gradients, without synchronization or advancing the step; the final call with `True` normalizes by each loss's `loss_weight` and the global token count, then synchronizes the gradients. In the two-phase calling pattern each phase is normalized globally, so the token counts of the microbatches do not need to be aligned.

## Loss overview

| Family | Losses | Pages |
|---|---|---|
| Supervised training | `CrossEntropyLoss`, `ChannelLoss`, `ChunkedCrossEntropyLoss`, `LigerFusedLinearCrossEntropyLoss`, `MSELoss` | [Cross-Entropy](CrossEntropy.md), [Chunked Cross-Entropy](ChunkedCrossEntropy.md), [MSE Loss](MSELoss.md), [Fused and Grouped Loss](Fused-and-Grouped-Loss.md) |
| Policy gradient | `GRPOLoss`, `PPOLoss`, `GSPOLoss`, `CISPOLoss`, `DISLoss`, `BNPOLoss`, `DRGRPOLoss`, `SAPOLoss`, `REALLoss`, `GPGLoss`, `DROLoss`, `GeoMeanLoss`, `DPPOTVLoss`, `DPPOKLLoss`, `ClipCovLoss`, `KLCovLoss`, `LigerFusedLinearGRPOLoss` | [GRPO Loss](GRPOLoss.md), [Policy Gradient Variants](Policy-Gradient-Variants.md), [Fused and Grouped Loss](Fused-and-Grouped-Loss.md) |
| Preference optimization | `DPOLoss`, `KTOLoss`, `SimPOLoss`, `CPOLoss`, `ORPOLoss` | [DPO Loss](DPOLoss.md) |
| Distillation | `GKDLoss`, `OPSDLoss` | [GKD Loss](GKDLoss.md), [Distillation Loss](Distillation-Loss.md) |
| Embedding | `InfonceLoss`, `CosineSimilarityLoss`, `ContrastiveLoss`, `OnlineContrastiveLoss` | [InfoNCE Loss](InfoNCELoss.md), [Embedding Loss Variants](Embedding-Loss-Variants.md) |
| Ranking / classification / scoring | `PointwiseRerankerLoss`, `ListwiseRerankerLoss`, `SeqClsLoss`, `RewardLoss`, `PPOValueLoss` | [Ranking and Classification Losses](Ranking-and-Classification-Loss.md) |

Teacher scoring is shared by GKD and GRPO objectives through `twinkle.teacher`; see [Teacher scoring components](Distillation-Loss.md).

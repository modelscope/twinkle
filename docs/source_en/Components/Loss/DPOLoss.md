# DPO Loss

Preference optimization losses align the policy directly with preference data, without training an explicit reward model. `DPOLoss`, `SimPOLoss`, `CPOLoss` and `ORPOLoss` require the batch to be interleaved as `[chosen_1, rejected_1, chosen_2, rejected_2, ...]`; `KTOLoss` handles unpaired single-piece feedback. They share the sequence-level logp computation and the chosen/rejected split of `PreferenceLossBase`.

```python
model.set_loss('DPOLoss', beta=0.1, loss_type='sigmoid')
# Run the reference model first (LoRA disabled) and pass the result into the training forward
ref_outputs = model.forward_only(inputs=dpo_batch, disable_lora=True)
model.forward_backward(inputs=dpo_batch, ref_outputs=ref_outputs.result)
model.clip_grad_and_step()
```

## DPOLoss

Bradley-Terry preference objective: `-log σ(β · (log π(y_w|x) - log π_ref(y_w|x) - log π(y_l|x) + log π_ref(y_l|x)))`.

| Argument | Meaning |
|---|---|
| `beta` | temperature; controls how far the policy may deviate from the reference policy, default 0.1 |
| `loss_type` | a single variant or a list of variants (weighted sum for MPO): `'sigmoid'` (default), `'hinge'`, `'ipo'`, `'kto_pair'`, `'discopop'` |
| `loss_weights` | per-variant weights when `loss_type` is a list; the length must match, and when not passed each is 1.0 |
| `label_smoothing` | soft labels; only available for the `'sigmoid'` variant |
| `reference_free` | no reference model; the log ratio uses the policy side only |
| `sft_weight` | weight of the SFT term added on the chosen response, to prevent likelihood displacement, default 0 |
| `ld_alpha` | length de-sensitivity coefficient: the shared prefix of chosen/rejected keeps full weight, while the length-dependent suffix is down-weighted by `ld_alpha` (policy side only) |
| `discopop_tau` | temperature of the DiscoPOP log-ratio modulation gate, default 0.05 |
| `f_divergence_type` | shape the preference difference with an f-divergence first: `'reverse_kl'` (default), `'forward_kl'`, `'js_divergence'`, `'alpha_divergence'`; the first two degenerate to the original Bradley-Terry difference |
| `f_alpha_divergence_coef` | coefficient of the `alpha_divergence` branch, default 0.5 |
| `ignore_index` | labels that are not scored, default -100 |

forward keywords: `outputs['logps']` (or `logits`) provides the policy side; the reference side can be given as `ref_outputs['logps']`, `ref_logps`, or directly as the sequence-level `ref_chosen_logps` / `ref_rejected_logps`. With `reference_free=True` no reference input is needed.

## KTOLoss

Unpaired preferences: each completion carries a single binary label (desirable / undesirable), and the score is taken against the reference point `z_KL` rather than against a paired sample.

| Argument | Meaning |
|---|---|
| `beta` | temperature of the implicit reward, default 0.1 |
| `desirable_weight` / `undesirable_weight` | weights of the desirable / undesirable sample terms, used to offset the count imbalance between the two kinds of samples; both default to 1.0 |

forward keywords: `label` (boolean label of each sample), `ref_outputs` / `ref_logps`, `z_kl`. `z_kl` is a detached, clamped KL estimate computed by the training loop from mismatched prompt-completion pairs (the KL batch), reduced to a scalar by the caller before being passed in; when `None`, it is anchored at 0.

## SimPOLoss

No reference model; the length-normalized sequence logp difference serves as the reward: `-log σ(β · (avg_logp_chosen - avg_logp_rejected) - γ)`.

| Argument | Meaning |
|---|---|
| `beta` | temperature, default 2.5 |
| `gamma` | target reward margin, default 0.5 |

## CPOLoss

The preference objective plus a behavior cloning term: the NLL on chosen, multiplied by `bc_coef` (default 1.0), is added to the preference loss; `beta` defaults to 0.1. No reference model is needed.

## ORPOLoss

SFT and preference alignment in one: the NLL on chosen plus a log-odds ratio term weighted by `lambda_orpo` (default 0.1). No reference model is needed.

> The companion metric is `DPOMetric`, see [DPOMetric](../Metrics/DPOMetric.md); it reads the same `ref_outputs` / `ref_logps`.

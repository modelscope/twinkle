# Muon Optimizer

`MuonClip` is a combined implementation of Muon and QK-Clip, located in `twinkle.module.optimizer`. Pass it by name to the model's `set_optimizer`:

```python
class MuonClip(torch.optim.Optimizer): ...
```

- Muon: for two-dimensional weight matrices, the momentum buffer is orthogonalized with Newton-Schulz before being applied, so that the update magnitudes are similar in every direction of the weight matrix and not dominated by the leading singular direction. See [Moonlight](https://arxiv.org/abs/2502.16982).
- QK-Clip: when the attention logit peak of a step exceeds `qk_clip_tau`, the Q/K projection weights and their pending updates are scaled by `sqrt(tau / max_logits)` at the same time. This pulls the logit back under the threshold without discarding the step's update. See the Kimi K2 report.

Biases, normalization layers, embeddings and the LM head are updated with plain AdamW; parameters matched by `exclude_keys` also go through AdamW. Every parameter handed to `MuonClip` is updated by some rule, so there is no need to configure a second optimizer as with `torch.optim.Muon`.

> MuonClip has only been verified on a single GPU. The Newton-Schulz iteration multiplies the momentum buffer by its own transpose; under FSDP2 or tensor parallel the parameters are shards, so what gets orthogonalized is a shard rather than the full matrix. Megatron models do not support MuonClip: `MegatronModel.set_optimizer` only accepts `'AdamW'` / `'MegatronOptimizer'` / `'default'` / `'Adam'`; any other name raises `NotImplementedError`.

## Configuration

`set_optimizer` takes `muon_config`, of type `MuonConfig` or a dict with the same fields:

```python
@dataclass
class MuonConfig:
    momentum: float = 0.95
    nesterov: bool = False
    newton_schulz_steps: int = 5
    qk_clip_tau: float = 10000.0
    qk_clip_enabled: bool = True
    rms_scale_factor: float = 0.2
    adamw_betas: Tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    exclude_keys: Sequence[str] = ('embed_tokens', 'lm_head')
    qk_keys: Sequence[str] = ('q_proj', 'k_proj', '.wq', '.wk')
```

- momentum: momentum coefficient of the Muon group
- nesterov: mix the raw gradient into the momentum buffer before orthogonalization; only takes effect for the Muon group
- newton_schulz_steps: number of orthogonalization iterations
- qk_clip_tau: attention logit upper bound that QK-Clip maintains
- qk_clip_enabled: whether to clip the Q/K group. When disabled, the attention wrapper that observes logits is not installed
- rms_scale_factor: scaling of the update after orthogonalization, relative to `sqrt(max(rows, cols))`
- adamw_betas / adamw_eps: AdamW coefficients and denominator epsilon for non-Muon groups
- exclude_keys: keywords of parameter names; matched parameters go through AdamW instead of Muon
- qk_keys: keywords of parameter names of the Q/K projections; QK-Clip only acts on these parameters

QK-Clip is a stabilization technique designed for pretraining from scratch; do not enable it when fine-tuning a model that is already trained. In practice, Qwen2.5 instruct triggers the scaling on every step under the default `qk_clip_tau`: within 6 steps the Q/K weight norm drops from 60 to 0.001 and the loss rises from 1.8 to 8, independent of the learning rate (the scaling does not multiply lr). Enable it only for pretraining from scratch, and set tau above the model's natural logit magnitude.

## Usage

```python
from twinkle.model import TransformersModel
from twinkle.module.optimizer import MuonConfig

model = TransformersModel(model_id='Qwen/Qwen3.5-4B')
model.set_optimizer(
    'MuonClip',
    lr=1e-4,
    muon_config=MuonConfig(momentum=0.95, qk_clip_enabled=True),
)
```

Only when `muon_config` is passed does `create_muon_param_groups` get called to tag parameter groups with `apply_muon` / `is_qk`, and the LM head name from the model architecture (e.g. `output` for internlm2, `transformer.output_layer` for chatglm) is appended to `exclude_keys`; the embedding side is excluded by module type and needs no key names.

Without `muon_config`, parameter groups carry none of these tags, and `MuonClip` applies Muon to all two-dimensional parameters by default (`apply_muon` defaults to `True`); embeddings and the LM head are no longer excluded, and QK-Clip never triggers (`is_qk` defaults to `False`). So when using `MuonClip`, pass `muon_config`. `muon_config` and `galore_config` are mutually exclusive; passing both raises `ValueError`.

# GaLore Optimizer

GaLore (Gradient Low-Rank Projection) projects the gradients of full-parameter training onto a low-rank subspace before the optimizer update. The optimizer state stores only the low-rank part, so GPU memory cost is close to LoRA while all parameters are updated. See the [GaLore](https://arxiv.org/abs/2403.03507) paper.

twinkle provides four GaLore optimizers, all under `twinkle.module.optimizer`. They can be passed by name to the model's `set_optimizer`:

```python
class GaLoreAdamW(torch.optim.Optimizer): ...
class GaLoreAdafactor(torch.optim.Optimizer): ...
class GaLoreAdamW8bit(torch.optim.Optimizer): ...
class QGaLoreAdamW8bit(torch.optim.Optimizer): ...
```

- GaLoreAdamW: low-rank gradient followed by an AdamW update
- GaLoreAdafactor: low-rank gradient followed by an Adafactor update; the state uses less GPU memory
- GaLoreAdamW8bit: low-rank gradient followed by an 8bit AdamW update; requires bitsandbytes
- QGaLoreAdamW8bit: Q-GaLore; the projection matrices are stored quantized; requires the `q_galore_torch` package

GaLore only makes sense for full-parameter training and cannot be used together with adapters such as LoRA.

## Configuration

`set_optimizer` takes `galore_config`, of type `GaLoreConfig` or a dict with the same fields:

```python
@dataclass
class GaLoreConfig:
    rank: int = 128
    target_modules: Optional[Union[str, List[str]]] = None
    update_proj_gap: int = 50
    galore_scale: float = 1.0
    proj_type: str = 'std'
    quantize: bool = False
    proj_quant: bool = False
    proj_bits: int = 4
    proj_group_size: int = 256
    cos_threshold: float = 0.4
    gamma_proj: int = 2
    queue_size: int = 5
```

- rank: rank of the low-rank projection
- target_modules: keywords of module names to apply GaLore to. The default is None, i.e. `nn.Linear` and `nn.Embedding` whose names contain `attn` or `mlp`
- update_proj_gap: update interval of the projection subspace, in optimizer steps
- galore_scale: scale factor applied to the projected gradient
- proj_type: projection type; one of `std`, `reverse_std`, `right`, `left`, `full`
- quantize: enable Q-GaLore; only takes effect for `QGaLoreAdamW8bit`. The remaining fields `proj_quant`, `proj_bits`, `proj_group_size`, `cos_threshold`, `gamma_proj`, `queue_size` are all arguments of this option

## Usage

```python
from twinkle.model import TransformersModel
from twinkle.module.optimizer import GaLoreConfig

model = TransformersModel(model_id='Qwen/Qwen3.5-4B')
model.set_optimizer(
    'GaLoreAdamW',
    lr=1e-4,
    galore_config=GaLoreConfig(rank=128, update_proj_gap=50),
)
```

`galore_config` only takes effect for the four GaLore optimizers listed above and is mutually exclusive with `muon_config`.

> Megatron models do not support GaLore optimizers: `MegatronModel.set_optimizer` only accepts `'AdamW'` / `'MegatronOptimizer'` / `'default'` / `'Adam'`; any other name raises `NotImplementedError`.

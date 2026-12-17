# GaLore优化器

GaLore（Gradient Low-Rank Projection）把全参数训练的梯度投影到低秩子空间再做优化器更新，优化器状态只保存低秩部分，显存开销接近 LoRA，但更新的是全部参数。论文见 [GaLore](https://arxiv.org/abs/2403.03507)。

twinkle 提供四个 GaLore 优化器，都在 `twinkle.module.optimizer` 下，可按名字传给模型的 `set_optimizer`：

```python
class GaLoreAdamW(torch.optim.Optimizer): ...
class GaLoreAdafactor(torch.optim.Optimizer): ...
class GaLoreAdamW8bit(torch.optim.Optimizer): ...
class QGaLoreAdamW8bit(torch.optim.Optimizer): ...
```

- GaLoreAdamW: 低秩梯度接 AdamW 更新
- GaLoreAdafactor: 低秩梯度接 Adafactor 更新，状态更省显存
- GaLoreAdamW8bit: 低秩梯度接 8bit AdamW 更新，需要 bitsandbytes
- QGaLoreAdamW8bit: Q-GaLore，投影矩阵量化后保存，需要 `q_galore_torch` 包

GaLore 只对全参数训练有意义，不能与 LoRA 等适配器一起使用。

## 配置

`set_optimizer` 接收 `galore_config`，类型为 `GaLoreConfig` 或同字段的 dict：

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

- rank: 低秩投影的秩
- target_modules: 应用 GaLore 的模块名关键字。默认为 None，即名称包含 `attn` 或 `mlp` 的 `nn.Linear` 与 `nn.Embedding`
- update_proj_gap: 投影子空间的更新间隔，单位为 optimizer step
- galore_scale: 投影梯度的缩放系数
- proj_type: 投影类型，可选为 `std`，`reverse_std`，`right`，`left`，`full`
- quantize: 启用 Q-GaLore，只对 `QGaLoreAdamW8bit` 生效，其余字段 `proj_quant`，`proj_bits`，`proj_group_size`，`cos_threshold`，`gamma_proj`，`queue_size` 均为此项的参数

## 用法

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

`galore_config` 只对上表四个 GaLore 优化器生效，与 `muon_config` 互斥。

> Megatron 模型不支持 GaLore 优化器：`MegatronModel.set_optimizer` 只接受 `'AdamW'` / `'MegatronOptimizer'` / `'default'` / `'Adam'`，其他名称抛 `NotImplementedError`。

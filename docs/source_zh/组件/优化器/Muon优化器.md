# Muon优化器

`MuonClip` 是 Muon 与 QK-Clip 的合并实现，位于 `twinkle.module.optimizer`，按名字传给模型的 `set_optimizer`：

```python
class MuonClip(torch.optim.Optimizer): ...
```

- Muon：对二维权重矩阵，先把动量缓冲做 Newton-Schulz 正交化再应用，使权重矩阵各方向的更新量级相近，不被主奇异方向主导。参考 [Moonlight](https://arxiv.org/abs/2502.16982)。
- QK-Clip：当一步的 attention logit 峰值超过 `qk_clip_tau` 时，把 Q/K 投影权重与其待应用更新同时缩放 `sqrt(tau / max_logits)`，把 logit 拉回阈值以内而不丢弃该步更新。参考 Kimi K2 报告。

偏置，归一化层，embedding 与 LM 头走普通 AdamW 更新，`exclude_keys` 命中的参数同样走 AdamW。交给 `MuonClip` 的每个参数都会被某种规则更新，不需要像 `torch.optim.Muon` 那样再配第二个优化器。

> MuonClip 只在单卡上验证过。Newton-Schulz 迭代对动量缓冲做自身转置相乘，FSDP2 或张量并行下参数是分片，正交化的是分片而不是完整矩阵。Megatron 模型不支持 MuonClip：`MegatronModel.set_optimizer` 只接受 `'AdamW'` / `'MegatronOptimizer'` / `'default'` / `'Adam'`，其他名称抛 `NotImplementedError`。

## 配置

`set_optimizer` 接收 `muon_config`，类型为 `MuonConfig` 或同字段的 dict：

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

- momentum: Muon 组的动量系数
- nesterov: 正交化前把原始梯度混入动量缓冲，只对 Muon 组生效
- newton_schulz_steps: 正交化迭代次数
- qk_clip_tau: QK-Clip 维持的 attention logit 上限
- qk_clip_enabled: 是否对 Q/K 组做 clip。关闭后不安装观测 logit 的 attention wrapper
- rms_scale_factor: 正交化后更新的缩放，相对 `sqrt(max(rows, cols))`
- adamw_betas / adamw_eps: 非 Muon 组的 AdamW 系数与分母 epsilon
- exclude_keys: 命中的参数名关键字走 AdamW 而非 Muon
- qk_keys: Q/K 投影的参数名关键字，QK-Clip 只作用于这些参数

QK-Clip 是为从零预训练设计的稳定手段，微调已训练好的模型不要开启：实测 Qwen2.5 instruct 在 `qk_clip_tau` 默认值下每步都触发缩放，6 步内 Q/K 权重范数从 60 降到 0.001，loss 从 1.8 升到 8，且与学习率无关（缩放不乘 lr）。只在从零预训练时开启，并把 tau 调到模型自然 logit 量级之上。

## 用法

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

传了 `muon_config` 才会调用 `create_muon_param_groups` 给参数组打上 `apply_muon` / `is_qk` 标记，并把模型架构里的 LM 头名（如 internlm2 的 `output`、chatglm 的 `transformer.output_layer`）追加进 `exclude_keys`；embedding 侧按模块类型排除，不需要键名。

不传 `muon_config` 时参数组没有这些标记，`MuonClip` 按默认值把 Muon 用在全部二维参数上（`apply_muon` 默认 `True`），embedding 与 LM 头不再被排除，QK-Clip 也不触发（`is_qk` 默认 `False`）。因此用 `MuonClip` 就应当传 `muon_config`。`muon_config` 与 `galore_config` 互斥，同时传会抛 `ValueError`。

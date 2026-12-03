# 序列并行 (SP)

序列并行沿序列维度将长序列分割到多个 GPU 上，使训练能处理超出单卡显存的序列长度。Twinkle 实现了 Ulysses 风格的序列并行，并可选地支持派生环形注意力。

## 概览

| 概念 | 说明 |
|------|------|
| **SequenceParallelConfig** | SP 配置数据类 |
| **SequenceParallelStrategy** | 封装 SP 生命周期的策略类 |
| **SequenceParallel** | 核心实现，处理填充/分割/聚合 |

## 配置

```python
from twinkle.model.transformers.strategy.sequence_parallel import SequenceParallelConfig

config = SequenceParallelConfig(
    enabled=True,           # 启用序列并行
    ulysses_size=None,      # Ulysses SP 并行度（若为 None 则从 DeviceMesh 自动推导）
)
```

## 配合 DeviceMesh 使用

在 `DeviceMesh.from_sizes()` 中设置 `ulysses_size` 即可激活 SP：

```python
from twinkle.utils import DeviceMesh

# 8 卡：4 路 Ulysses SP × 2 路数据并行
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=2,
    ulysses_size=4,
)
```

## 工作原理

1. **填充** — 输入序列被填充到可被 SP 并行度整除的长度
2. **分割** — 填充后的输入沿序列维度均匀分配到各 SP rank
3. **分布式注意力** — SDPA 和 FlashAttention 2/3 被 patch 为在注意力计算前后执行 Ulysses all-to-all 通信
4. **聚合** — 收集实际存在的 logps、entropies、values 及请求的 logits，再交给原有完整序列 loss

## 支持的注意力后端

| 后端 | 状态 |
|------|------|
| FlashAttention 2 / 3 | 支持 Ulysses 和 packed/padding-free 路径，需要兼容的 kernel |
| SDPA | 支持（仅非打包批次）|
| 派生环形注意力 | 需要 CUDA FlashAttention 2/3；不兼容平台在初始化时明确报错 |

## Qwen3.5 线性注意力

SP 自动检测 Qwen3.5 GatedDeltaNet 线性注意力层，并应用 `Qwen3_5GatedDeltaNetUlyssesPatch`，确保混合注意力架构下序列并行的正确性。

## MoE 辅助损失

对于 MoE 模型，SP 自动安装前向 hook，在计算辅助损失前跨 SP rank 聚合路由 logits，确保负载均衡信号的正确性。

## 关键约束

- Ulysses 宽度取 `gcd(num_key_value_heads, ulysses_size)`：KV 头数不够整除时，Ulysses 只占能整除的部分，其余并行度派生为环形注意力（`ulysses × ring = ulysses_size`）
- 打包/padding-free 批次需要 FlashAttention 2 或 3
- 派生环形注意力要求 `batch_size == 1`（打包格式），且每条打包序列填充后的长度能被 `2 × ring 宽度` 整除
- Qwen3.5 线性注意力的 SP 不支持派生环形注意力（ring 宽度 > 1 时报错）
- `torch.distributed` 必须已初始化

## 隔离每个模型的 SP 上下文

每个 SequenceParallelStrategy 持有自己的 SequenceParallel 上下文，保存该模型的通信组、rank 和当前 batch 状态，以支持 dpo 这种多个模型的算法同时开启 sp 训练。

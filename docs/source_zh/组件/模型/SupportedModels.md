# 支持的模型

Twinkle 支持任何兼容 HuggingFace Transformers 或 Megatron-LM 的模型。以下是经过测试的模型列表。

## 语言模型

| 模型系列 | 模型 ID | 参数量 | 特性 |
|:---------|:--------|:-------|:-----|
| Qwen 3.8 | `Qwen/Qwen3.8-27B` | 27B | 思考模式 |
| Qwen 3.6 | `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.6-35B-A3B` | 27B、35B-A3B | MoE、思考模式 |
| Qwen 3.5 | `Qwen/Qwen3.5-0.6B` ~ `Qwen/Qwen3.5-235B-A22B` | 0.6B–235B | MoE、思考模式 |
| Qwen 2.5 | `Qwen/Qwen2.5-0.5B` ~ `Qwen/Qwen2.5-72B` | 0.5B–72B | Dense |
| DeepSeek V4 | `deepseek-ai/DeepSeek-V4` | 685B MoE | 自定义 DSML 编码 |
| DeepSeek R1 | `deepseek-ai/DeepSeek-R1` | 685B MoE | 推理 |
| LLaMA 3 | `meta-llama/Llama-3.3-70B-Instruct` | 8B–70B | Dense |
| Mistral | `mistralai/Mistral-7B-v0.3` | 7B | Dense |
| Yi | `01-ai/Yi-1.5-34B` | 6B–34B | Dense |
| GLM-4 | `THUDM/glm-4-9b-chat` | 9B | Dense |
| InternLM 2.5 | `internlm/internlm2_5-7b-chat` | 7B–20B | Dense |

## 视觉语言模型

| 模型系列 | 模型 ID | 特性 |
|:---------|:--------|:-----|
| Qwen 3.5 VL | `Qwen/Qwen3.5-VL-3B` ~ `Qwen/Qwen3.5-VL-72B` | 图片、视频 |
| Qwen 2.5 VL | `Qwen/Qwen2.5-VL-7B-Instruct` | 图片、视频 |
| InternVL 2.5 | `OpenGVLab/InternVL2_5-8B` | 图片 |

## 嵌入模型

| 模型系列 | 模型 ID | 训练方法 |
|:---------|:--------|:---------|
| Qwen3 Embedding | `Qwen/Qwen3-Embedding-0.6B` | InfoNCE 对比学习 |
| GTE | `thenlper/gte-large-zh` | InfoNCE 对比学习 |

## 模型加载

```python
from twinkle.model import TransformersModel

# 从 ModelScope 加载（ms:// 前缀）
model = TransformersModel(model_id='ms://Qwen/Qwen3.5-4B')

# 从 HuggingFace 加载（hf:// 前缀）
model = TransformersModel(model_id='hf://meta-llama/Llama-3.3-70B-Instruct')

# 本地路径
model = TransformersModel(model_id='/path/to/model')
```

## 框架支持

| 框架 | 类名 | 适用场景 |
|:-----|:-----|:---------|
| Transformers | `TransformersModel` | 通用训练（SFT、RLHF、DPO）|
| Transformers + Multi-LoRA | `MultiLoraTransformersModel` | 多租户训练 |
| Megatron-LM | `MegatronModel` | 大规模分布式预训练 |
| Megatron + Multi-LoRA | `MultiLoraMegatronModel` | 大规模多租户 |

## 精度支持

`mixed_precision` 的取值与后端有关：

| 模式 | 说明 |
|:-----|:-----|
| `bf16` | BFloat16 混合精度，两个后端的默认值 |
| `fp16` | Float16 混合精度，可配 `grad_scaler_config` |
| `no` | 不做精度转换，按参数自身 dtype 计算 |
| `fp8` | `TransformersModel` 的签名接受该取值，但 FSDP 的精度解析与 `no` 相同（基准 dtype 为 None，跟随各参数自身 dtype）；Megatron 的 fp8 走 `fp8_param` 等 `TransformerConfig` 字段，经 kwargs 传入 |

`MegatronModel` 的 `mixed_precision` 只接受 `'no'` / `'fp16'` / `'bf16'`。

## 并行策略

并行度统一在 `DeviceMesh.from_sizes(...)` 上声明，再由各后端消费：

| 策略 | 配置 | 后端 |
|:-----|:-----|:-----|
| DDP / FSDP | `strategy='accelerate'`（默认）+ `ddp_config` / `fsdp_config` | Transformers |
| 原生 FSDP2 | `strategy='native_fsdp'` | Transformers |
| DeepSpeed | `strategy='deepspeed'` + `deepspeed_config` | Transformers |
| 数据并行 | `dp_size` / `fsdp_size` | 两者 |
| 张量并行 | `tp_size` | Megatron |
| 流水线并行 | `pp_size` | Megatron（Transformers 下 `pp_world_size > 1` 报错）|
| 上下文并行 | `cp_size` | 两者 |
| Ulysses 序列并行 | `ulysses_size` | Transformers |
| Megatron 序列并行 | `sequence_parallel=True` | Megatron（MoE + TP 时自动开启）|
| 专家并行 | `ep_size` / `etp_size` | 两者（Transformers 侧自动切到原生 FSDP）|

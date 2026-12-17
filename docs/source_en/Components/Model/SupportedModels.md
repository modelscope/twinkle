# Supported models

Twinkle supports any model compatible with HuggingFace Transformers or Megatron-LM. The following is the list of tested models.

## Language models

| Model series | Model ID | Parameters | Features |
|:---------|:--------|:-------|:-----|
| Qwen 3.8 | `Qwen/Qwen3.8-27B` | 27B | Thinking mode |
| Qwen 3.6 | `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.6-35B-A3B` | 27B, 35B-A3B | MoE, thinking mode |
| Qwen 3.5 | `Qwen/Qwen3.5-0.6B` ~ `Qwen/Qwen3.5-235B-A22B` | 0.6B–235B | MoE, thinking mode |
| Qwen 2.5 | `Qwen/Qwen2.5-0.5B` ~ `Qwen/Qwen2.5-72B` | 0.5B–72B | Dense |
| DeepSeek V4 | `deepseek-ai/DeepSeek-V4` | 685B MoE | Custom DSML encoding |
| DeepSeek R1 | `deepseek-ai/DeepSeek-R1` | 685B MoE | Reasoning |
| LLaMA 3 | `meta-llama/Llama-3.3-70B-Instruct` | 8B–70B | Dense |
| Mistral | `mistralai/Mistral-7B-v0.3` | 7B | Dense |
| Yi | `01-ai/Yi-1.5-34B` | 6B–34B | Dense |
| GLM-4 | `THUDM/glm-4-9b-chat` | 9B | Dense |
| InternLM 2.5 | `internlm/internlm2_5-7b-chat` | 7B–20B | Dense |

## Vision-language models

| Model series | Model ID | Features |
|:---------|:--------|:-----|
| Qwen 3.5 VL | `Qwen/Qwen3.5-VL-3B` ~ `Qwen/Qwen3.5-VL-72B` | Image, video |
| Qwen 2.5 VL | `Qwen/Qwen2.5-VL-7B-Instruct` | Image, video |
| InternVL 2.5 | `OpenGVLab/InternVL2_5-8B` | Image |

## Embedding models

| Model series | Model ID | Training method |
|:---------|:--------|:---------|
| Qwen3 Embedding | `Qwen/Qwen3-Embedding-0.6B` | InfoNCE contrastive learning |
| GTE | `thenlper/gte-large-zh` | InfoNCE contrastive learning |

## Model loading

```python
from twinkle.model import TransformersModel

# Load from ModelScope (ms:// prefix)
model = TransformersModel(model_id='ms://Qwen/Qwen3.5-4B')

# Load from HuggingFace (hf:// prefix)
model = TransformersModel(model_id='hf://meta-llama/Llama-3.3-70B-Instruct')

# Local path
model = TransformersModel(model_id='/path/to/model')
```

## Framework support

| Framework | Class | Use case |
|:-----|:-----|:---------|
| Transformers | `TransformersModel` | General training (SFT, RLHF, DPO)|
| Transformers + Multi-LoRA | `MultiLoraTransformersModel` | Multi-tenant training |
| Megatron-LM | `MegatronModel` | Large-scale distributed pretraining |
| Megatron + Multi-LoRA | `MultiLoraMegatronModel` | Large-scale multi-tenant |

## Precision support

The accepted values of `mixed_precision` depend on the backend:

| Mode | Description |
|:-----|:-----|
| `bf16` | BFloat16 mixed precision; the default for both backends |
| `fp16` | Float16 mixed precision; can be configured with `grad_scaler_config` |
| `no` | No precision conversion; computation follows each parameter's own dtype |
| `fp8` | The signature of `TransformersModel` accepts this value, but FSDP's precision resolution treats it the same as `no` (the base dtype is None and follows each parameter's own dtype). Megatron's fp8 goes through `TransformerConfig` fields such as `fp8_param`, passed in through kwargs |

The `mixed_precision` of `MegatronModel` only accepts `'no'` / `'fp16'` / `'bf16'`.

## Parallel strategies

Parallel degrees are declared uniformly on `DeviceMesh.from_sizes(...)` and then consumed by each backend:

| Strategy | Configuration | Backend |
|:-----|:-----|:-----|
| DDP / FSDP | `strategy='accelerate'` (default) + `ddp_config` / `fsdp_config` | Transformers |
| Native FSDP2 | `strategy='native_fsdp'` | Transformers |
| DeepSpeed | `strategy='deepspeed'` + `deepspeed_config` | Transformers |
| Data parallel | `dp_size` / `fsdp_size` | Both |
| Tensor parallel | `tp_size` | Megatron |
| Pipeline parallel | `pp_size` | Megatron (`pp_world_size > 1` raises an error under Transformers)|
| Context parallel | `cp_size` | Both |
| Ulysses sequence parallel | `ulysses_size` | Transformers |
| Megatron sequence parallel | `sequence_parallel=True` | Megatron (enabled automatically with MoE + TP)|
| Expert parallel | `ep_size` / `etp_size` | Both (the Transformers side switches to native FSDP automatically)|

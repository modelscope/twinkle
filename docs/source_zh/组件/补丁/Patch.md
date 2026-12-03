# Patch

Patch 给模型或引擎打补丁：改变训练任务形态（如把因果 LM 改成句向量模型）、绕过上游代码的缺陷、或适配特定硬件。大部分训练不需要它，模型内部已按任务自动挂好必要的补丁。

## 接口

```python
class Patch:

    def __call__(self, module, *args, **kwargs):
        ...                       # 打补丁，module 可以是 nn.Module 或其列表

    def unpatch(self, module, *args, **kwargs):
        ...                       # 撤销，基类抛 NotImplementedError
```

两种用法：

```python
model.apply_patch(SomePatch, **kwargs)        # 远程调用，在模型侧打补丁

from twinkle.patch import apply_patch, apply_context
apply_patch(module, SomePatch, **kwargs)      # 直接对本地 module 打补丁
with apply_context(module, SomePatch):        # 进入时打、退出时 unpatch（异常也撤销）
    ...
```

`apply_context` 要求补丁实现 `unpatch`。补丁也可以从 Hub 或本地路径加载：

```python
model.apply_patch('ms://twinkle-kit/qwen3_moe_transformers4_patch')
apply_patch(module, '/path/to/patch_dir')
```

> 按名称解析时查的是 `twinkle.patch` 的命名空间，那里只导出 `apply_patch` / `apply_context` / `Patch`；具体补丁类在各子模块里，要传类本身（`from twinkle.patch.transformers_emb import TransformersEmbeddingPatch`）或插件 id，不能只传类名字符串。

## 内置补丁

| 补丁 | 作用 |
|---|---|
| `TransformersEmbeddingPatch` / `MegatronEmbeddingPatch` | 把因果 LM 改成句向量特征提取器，可 `unpatch` |
| `MegatronHiddenPassthroughPatch` | 把最后一个 PP chunk 的 `output_layer` 换成 identity，透出 hidden states |
| `TransformersValuePatch` | 让 seq_cls 头输出逐 token 分数（跳过 HF 内部池化），供 PPO critic 用 |
| `TransformersGenerativeRerankerPatch` | 包装 `lm_head`，输出逐 token 相关性分数 `[B, T, 1]` |
| `TransformersFusedCEPatch` | 跳过 `lm_head` 矩阵乘，交给融合线性 CE 损失 |
| `GatedDeltaNetPaddingFreePatch` | GatedDeltaNet 的 padding-free 适配 |
| `Qwen3VLDeepstackSPPatch` | 让 Qwen3-VL 的 `_deepstack_process` 支持序列并行 |
| `NoSplitModulesPatch` | 设置 `_no_split_modules`，让 FSDP2 按层边界切分 |
| `DeepSpeedLeafModulesPatch` | 把 MoE block 标记为 ZeRO-3 leaf module |
| `DeepSpeedParamWrapperPatch` / `DeepSpeedModulesToSavePatch` | ZeRO-3 下 `ParamWrapper.get_param` / `ModulesToSaveWrapper.__setattr__` 的兼容修正 |
| `DeepSpeedHookReorderPatch` | `deepspeed.initialize` 之后重排 forward pre-hook |
| `MegatronBatchedP2PGroupPatch` | 把 `_batched_p2p_ops` 放到 WORLD 组，避免子组 P2P 的 PP 挂起 |
| `MegatronPeft` | 让 peft 适配 Megatron：跳过 `_check_merge_allowed`，并按 `share_embeddings_and_output_weights` 判定 tied 模块（Megatron 的 `TransformerConfig` 没有 `.get()`）；进程内只打一次 |
| `TorchDCPParallelReaderPatch` | 并行 + 进度条的 DCP `read_data`，加快 checkpoint 加载 |
| `MegatronDCPValidationPatch` | 跳过 torch DCP 的分片重叠 / 全局计划校验（对 mcore 冗余且慢） |
| `Qwen3ChatTemplate` / `Qwen3AllowToolTailTemplate` | 就地修 Qwen3.x chat template 的解析缺陷 / 放宽 `multi_step_tool` 检查 |
| `VLLMLoraWeights` / `VLLMMoEWeights` | vLLM 侧 LoRA / MoE 权重加载适配 |

NPU 与量化相关的适配是函数形式（`patch_megatron_gdn`、`patch_megatron_moe`、`patch_megatron_norm`、`patch_megatron_optimizer`、`patch_megatron_fsdp_checkpoint`、`apply_awq_compat`、`patch_lora_weight_loader`），由模型加载路径按平台调用，不经过 `Patch` 基类。

> 细碎的模型适配补丁建议放在 ModelScope / Hugging Face 的模型库里以插件方式加载，便于随上游版本更新。

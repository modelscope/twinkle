# Padding-Free 训练

Padding-free（打包）把多条序列拼接成一行送入模型，用 `position_ids` 标记序列边界（每条序列从 0 重新计数），从而不在 padding token 上做无效计算。

```text
填充方式:   [tok tok tok PAD PAD PAD]  [tok tok PAD PAD PAD PAD]
打包方式:   [tok tok tok tok tok ...]   ← 一行内多条序列，无 padding
```

## 两种启用方式

模型侧：把 `InputProcessor` 的 `padding_free` 打开，只拼接当前 batch 内的样本。

```python
from twinkle.processor import InputProcessor

model.set_processor(InputProcessor, padding_free=True)
```

数据集侧：用 `PackingDataset` / `IterablePackingDataset` 按 `max_length` 装箱，使各 batch 长度接近。

```python
from twinkle.dataset import PackingDataset, DatasetMeta

dataset = PackingDataset(DatasetMeta(...), packing_num_proc=8)
dataset.set_template('Qwen3_5Template', max_length=2048)   # 装箱目标长度取 template.max_length
dataset.map(...)
dataset.encode()
dataset.pack_dataset()
```

装箱在 `encode` 之后进行，并写入 `position_ids`。`InputProcessor` 检测到一行内 `position_ids` 多次归零（`_is_packed_position_ids`）就按 packed 批次处理，因此数据集侧装箱不需要再显式打开 `padding_free`。

Megatron 后端下 `padding_free=True` 要求 `variable_seq_lengths=True`，否则 `set_processor` 抛 `ValueError`：打包后 batch 维为 1，定长 micro batch 切分无法进行。

## 边界信息如何传到 kernel

`InputProcessor` 从 `position_ids` 中 0 的位置推出累积序列长度（`_get_packed_seq_params`）：

- transformers + GatedDeltaNet：写入 `cu_seq_lens_q`、`cu_seq_lens_k`、`max_length_q`、`max_length_k`
- megatron：写入 `packed_seq_params`（`qkv_format='thd'`）

序列并行、上下文并行或 fp8/fp4 对齐（`seq_align_to`）需要补齐长度时，按段或按整行补 pad，补出的 token 带 `labels=-100`、`loss_scale=0`，不参与损失；补齐发生在推导 `cu_seqlens` 之前，所以 packed 参数描述的是补齐后的布局。

## 注意力后端要求

打包行必须使用 FlashAttention 家族后端（`attn_implementation` 名字含 `flash_attention` 或 `flash_attn`，如 `flash_attention_2`、`flash_attention_3`）。序列边界只经 `cu_seqlens` 交给 FA 的 varlen kernel；twinkle 不为 transformers 的打包行构造块对角 4D mask，SDPA / eager 拿到的仍是整行的因果 mask，拼接后的各条序列会互相注意，结果不正确。

| 注意力后端 | 打包批次 |
|-----------|---------|
| `flash_attention_2` / `flash_attention_3` | 支持 |
| `sdpa` | 不支持 |
| `eager` | 不支持 |

代码中的显式守卫：

- GatedDeltaNet 模型（未启用序列并行）：非 FA 后端直接抛 `RuntimeError`
- 序列并行 + 打包输入：要求 FA2/3，否则抛 `NotImplementedError`；SDPA 后端遇到 `padding_free` 直接抛 `RuntimeError`

## 训练前缀共享

使用 Transformers 后端和兼容的 SDPA 解码器时，传入 `share_prefix=True` 可以在每个 rank 的本地微批中复用公共前缀。

```python
model.forward_backward(inputs=batch, micro_batch_size=2, share_prefix=True)
model.clip_grad_and_step()
```

模型只计算一次公共前缀。因果掩码让每个后缀只能读取该前缀和自己的历史 token。loss 只需要 token logprob 时，Twinkle 对每个打包位置的词表分数做一次归一化，再按各分支的标签取分。取出的 token 分数保持原样本布局，反向时各分支梯度汇入同一个前缀。需要完整 logits 或特殊打分的模式仍使用原样本布局的 logits。

完整注意力路径适用于 Llama、Qwen2 和 Qwen3。Qwen2.5-VL 可以复用图像前的公共文本，并分别处理各样本的图像。Dense Qwen3.5 的文本输入可在单设备 FP32、Torch GDN 算子下复用前缀，按递推块对齐前缀，并让各后缀从同一份可反传的卷积历史和递推状态开始。不兼容的模型、输入与算子，以及掩码过大的批次，会使用普通前向流程。

对 Llama、Qwen2 和 Qwen3，如果整个微批共用一个前缀无法满足注意力预算，Twinkle 还会尝试对相邻样本分组。例如，同一微批按 A1、A2、B1、B2 排列时，两个长提示词可各自占用一行 SDPA 输入。当相邻两条样本打包后的注意力分数数量不超过原有两行时，才将它们归为一组。组内最短的相邻匹配长度决定共享前缀。各组补齐后，掩码总元素数不能超过原始注意力预算和 64 × 1024²。DP 分发和微批切分不调整样本顺序。该路径不支持 SP、CP 或多层分叉。

所有命中前缀共享的路径都支持交叉熵和仅需对数概率的 GRPO 按需投影。LM head 投影各组监督列的并集，忽略位置返回零。若需要所有位置的分数，可显式指定 `output_fields=('logps',)`，此时关闭按需投影。未命中共享时沿用普通训练路径。

### 昇腾 BF16 实验路径

使用 `share_prefix=True`、`mixed_precision='bf16'`、`attn_implementation='flash_attention_2'`，处理器设为右补齐、`padding_free=False`。Dense Qwen3.5 需要 FLA。Llama、Qwen2、Qwen3 仅使用全注意力。打包时先放所有前缀，再放非空后缀。全注意力在 RoPE 后收集 K/V，用独立的 Q/K 累积长度和固定 2048 × 2048 右下因果模板，每层调用一次 TND 算子。GDN 为各分支补上对应的卷积历史，并将前缀末态按分支索引传入后缀计算。前向会检查所有预期层是否收到布局。该路径不支持 SP/CP、多模态输入、多层树或滑窗。

请将同组已编码样本相邻放置。DP 保留原来的分片边界，避免改变各卡的样本权重。每张卡在容量允许时优先沿公共前缀较短的边界切分微批。超大组可拆分，各子组独立计算前缀。动态微批采用连续切分，替代 FFD/KK，按原始补齐长度限制预算，确保回退时不超限。预打包数据请使用普通路径。

运行 `bash cookbook/transformers/check_prefix_npu.sh` 执行算子、混合层和 CPU 测试。在命令后附上本地 Qwen3.5-4B 路径，可分进程比较普通训练、Padding-Free、前缀共享下的 SFT 和固定轨迹 GRPO。设 `NPROC_PER_NODE=2` 可运行双卡 FSDP2 基准。分别检查各 rank 的 loss 和显存峰值，每步取最慢 rank 的时间。命中率按微批统计，不含 rollout。

默认每个 rank 使用 4 条合成样本，每条含 2048 个提示词 token 和 512 个回复 token。SFT 共用一个提示词，GRPO 分两组。首次反向传播后、参数更新前比较精度。各模式的 GRPO 使用普通训练首步分离梯度后的回复对数概率作为旧策略。加上 `--ablation` 可额外运行 `shared_full`，保留前缀共享并请求完整对数概率，从而关闭仅对监督位置做投影的优化。压缩比为逻辑输入 token 数除以实际进入解码器的 token 数。

在 `prefix-results.*/reports/summary.txt` 查看误差和耗时。完成状态只表示运行结束，精度需单独判断。报告压缩包不包含本地基准张量。保留运行目录，在原命令末尾追加 `--resume prefix-results.<id>` 即可重试未完成项。更改代码、设备、模型权重或配置时请新开一次运行。

使用融合 LM Head 的 loss 沿用原有执行路径。

在 Twinkle 仓库根目录运行 `bash cookbook/transformers/shared_prefix.sh`，即可用公开模型和合成数据比较开启与关闭时的训练 loss。昇腾上可加 `--device npu --model-id /path/to/Qwen3.5-4B` 验证 GDN 路径，示例会在参数更新前检查实际输入布局。

## GatedDeltaNet 补丁（Qwen3.5 / Qwen4Exp）

Qwen3.5 是标准注意力与 GatedDeltaNet 线性注意力的混合架构。原生 torch 版 GatedDeltaNet 不在打包边界重置线性注意力状态，前一条序列的状态会泄漏到后一条。

`GatedDeltaNetPaddingFreePatch`（`twinkle.patch.gdn_padding_free`）按层的 `linear_attn` 类型识别目标，不看模型名，支持 `Qwen3_5GatedDeltaNet`、`Qwen3_5MoeGatedDeltaNet`、`Qwen4ExpTextGatedDeltaNet`。模型 wrap 之前由 `_ensure_gdn_padding_free_patch` 自动应用，启用序列并行时跳过。

补丁做两件事：

1. 替换 decoder layer 的 `forward`：当该层 `layer_type == 'linear_attention'` 且输入带 `cu_seq_lens_q` 时，把它传进 `linear_attn`，其余层走原路径
2. 替换 GatedDeltaNet 的 `forward`：调用期间把 `causal_conv1d_fn` 与 `chunk_gated_delta_rule` 换成带 `cu_seqlens` 的 flash-linear-attention kernel 包装，调用结束在 `finally` 中还原；同时剔除 `cu_seq_lens_*` / `max_length_*`，避免 FA 的元数据泄漏给 FLA

`Qwen4ExpTextGatedDeltaNet` 原生转发 varlen 参数，只 patch GatedDeltaNet 本身，不改 decoder layer。

### 要求

- 需安装 `flash-linear-attention`，缺失时抛 `NotImplementedError`（提示安装该包或关闭 padding_free/packing）
- NPU 上改用 `twinkle.kernel.ops.fla.npu` 的 `npu_causal_conv1d_fn`（模块带 `_twinkle_npu_patched` 标记时生效）
- 启用序列并行时由 `Qwen3_5GatedDeltaNetUlyssesPatch` 接管；打包的 Qwen3.5 序列并行需要 FLA 或受支持的原生 GDN kernel，否则抛 `NotImplementedError`

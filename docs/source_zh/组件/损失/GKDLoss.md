# GKD 损失

`GKDLoss` 是在线蒸馏损失（Generalized Knowledge Distillation，arxiv 2306.13649）：在学生自己生成的 token 上，用 β 加权的 Jensen-Shannon 散度拉近学生与教师的分布。

`JSD_β(S‖T) = β·KL(T‖M) + (1-β)·KL(S‖M)`，`M = β·T + (1-β)·S`。`β=0` 退化为前向 KL（mean-seeking），`β=1` 为反向 KL（mode-seeking），`β=0.5` 是对称 JSD。

```python
model.set_loss(GKDLoss, beta=0.5, temperature=1.0)
# 教师先对学生 rollout 打分，结果随学生 forward 传入
model.forward_backward(inputs, teacher_logits=teacher_logits)
# 或远程 API 教师（vLLM 兼容 /v1/completions 的 prompt_logprobs）：
model.forward_backward(inputs, teacher_topk_logprobs=lp, teacher_topk_indices=ids)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `beta` | JSD 混合中教师的权重，须在 [0, 1]，默认 0.5 |
| `temperature` | 散度计算前对 logits 的 softmax 温度，须大于 0，默认 1.0 |
| `ignore_index` | 不计分的 label，默认 -100 |
| `chunk_size` | 每块处理的有效 token 数，分块计算以控制峰值显存，默认 512 |
| `sft_alpha` | 数据集标注行上附加 SFT 交叉熵项的权重，默认 0（纯蒸馏） |

## forward 关键字

| 键 | 含义 |
|---|---|
| `outputs['logits']` | 学生模型的整词表 logits（`require_logits=True`） |
| `teacher_logits` | 本地教师的全词表 logits `[batch, seq_len, vocab]` |
| `teacher_topk_logprobs` / `teacher_topk_indices` | 远程教师 API 返回的 top-k log 概率与对应 token id，二者成对 |
| `topk` | 与 `teacher_logits` 一起用时，只取教师分布的 top-k token 参与散度，进一步省显存 |
| `apply_sft_loss` | 本行数据来自标注数据集时置 `True`，附加 `sft_alpha × SFT` 项；学生自生成行保持纯蒸馏 |

教师输入二选一：`teacher_logits`，或 `teacher_topk_logprobs` + `teacher_topk_indices`；都没有时报错。学生 logits 与 labels 长度不一致时按 labels 右对齐（多模态模型的额外前缀 logits 被裁掉），教师输入过长时同样截齐。

教师张量采用 response frame。服务端边界允许两种 top-k 行表示：dense 行 padding 到编码输入长度，或 response-framed 的 list（每个 response position 一行）；同一 batch 不能混用。`TeacherCluster` 会生成 `GKDLoss` 所需的表示。

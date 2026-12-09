# 蒸馏损失

`OPSDLoss` 是 on-policy 蒸馏：在学生自己生成的 token 上，把学生的逐 token 概率拉向教师。它不需要整词表 logits，只比较采样 token 的 log 概率，因此教师可以是任何能对同一批 token 打分的模型或 API。全词表散度的蒸馏用 [GKD 损失](GKDLoss.md)。

## OPSDLoss

On-Policy Self-Distillation（arxiv 2601.18734）：同一个模型分别扮演教师与学生，只差 prompt——学生只看问题，教师看问题加评分依据等特权信息。两次 forward 对同一批 response token 打分，逐 token 对齐是精确的。

逐 token 损失用 k3 估计器：`r = teacher_logp - student_logp`（教师侧 detach），`exp(r) - r - 1`。教师给的概率更高时把学生的 logp 拉上去，反之压低；不需要优势或奖励。聚合与 BNPO 一致（响应 token 求和除以 token 数）。

| 参数 | 含义 |
|---|---|
| `beta` | KL 惩罚系数（继承自 `GRPOLoss`），默认 0 |
| `reverse` | `True`（默认）取 `r = teacher - student`，与论文的策略梯度方向一致；`False` 反向 |
| `ignore_index` | 不计分的 label，默认 -100 |

forward 关键字：`teacher_logps`，或走参考通道的 `ref_logps`。必须是 **response-only** 形式（每个可训练 token 一个 logp，与学生的计分 mask 对齐），教师与学生的 prompt 长度不同，不能传整条右 padding 的序列。

## Teacher 打分组件

`twinkle.teacher` 提供 GKD 与 GRPO teacher 目标共用的后端无关 teacher 层：

| 组件 | 职责 |
|---|---|
| `ModelTeacherScorer` | 以 `output_frame='response'` 运行冻结模型，返回 full-vocab logits 或 teacher top-k support。 |
| `SamplerTeacherScorer` | 使用 `SamplingParams(max_tokens=0, prompt_logprobs=K)`，返回 sampled-token logps 或 top-k prompt logprobs；不能提供 full-vocab logits。 |
| `TeacherCluster` | 每个样本只路由到一个 scorer，恢复原始行顺序，并在 teacher 编码前应用可选 privileged view。 |
| `TeacherScores` | 在 response frame 中承载 `logits`、`topk_indices`、`topk_logprobs` 或 `logps`，并转换为 GKD forward 关键字。 |

```python
from twinkle.teacher import ModelTeacherScorer, TeacherCluster

teacher = TeacherCluster([
    ModelTeacherScorer(model=teacher_model, micro_batch_size=1, vocab_size=student_vocab_size),
])
scores = teacher.score_gkd(features, topk=None)  # None 表示 full vocabulary
model.forward_backward(inputs=features, **scores.gkd_kwargs(topk=None, apply_sft_loss=False))
```

Teacher 与 student 的 response token ids 必须完全一致。privileged prompt 或图像只能替换 teacher 输入。多教师使用路由 tag，不做加权混合；缺失或未知 tag 会 fail-fast。sampler teacher 的 `max_model_len` 必须覆盖 prompt + response + 1 个 scoring token，top-k 宽度不得超过引擎 `max_logprobs`。

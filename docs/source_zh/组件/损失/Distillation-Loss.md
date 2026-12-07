# 蒸馏损失

`OPSDLoss` 与 `MOPDLoss` 是 on-policy 蒸馏：在学生自己生成的 token 上，把学生的逐 token 概率拉向教师。它们不需要整词表 logits，只比较采样 token 的 log 概率，因此教师可以是任何能对同一批 token 打分的模型或 API。全词表散度的蒸馏用 [GKD 损失](GKDLoss.md)。

## OPSDLoss

On-Policy Self-Distillation（arxiv 2601.18734）：同一个模型分别扮演教师与学生，只差 prompt——学生只看问题，教师看问题加评分依据等特权信息。两次 forward 对同一批 response token 打分，逐 token 对齐是精确的。

逐 token 损失用 k3 估计器：`r = teacher_logp - student_logp`（教师侧 detach），`exp(r) - r - 1`。教师给的概率更高时把学生的 logp 拉上去，反之压低；不需要优势或奖励。聚合与 BNPO 一致（响应 token 求和除以 token 数）。

| 参数 | 含义 |
|---|---|
| `beta` | KL 惩罚系数（继承自 `GRPOLoss`），默认 0 |
| `reverse` | `True`（默认）取 `r = teacher - student`，与论文的策略梯度方向一致；`False` 反向 |
| `ignore_index` | 不计分的 label，默认 -100 |

forward 关键字：`teacher_logps`，或走参考通道的 `ref_logps`。必须是 **response-only** 形式（每个可训练 token 一个 logp，与学生的计分 mask 对齐），教师与学生的 prompt 长度不同，不能传整条右 padding 的序列。

## MOPDLoss

Multi-Teacher On-Policy Distillation（arxiv 2606.30406）：把 OPSD 推广到 K 个领域教师。K 路 `teacher_logps` 先融合成一个目标分布——按权重对教师概率做加权平均（log 空间用 `logsumexp` 稳定计算）：

`teacher_logp_mix = log Σ_k w_k · p_k`

再用 OPSD 的同一 k3 代理把学生拉向这个混合分布。用概率混合而不是逐教师损失求和或几何平均：目标仍是单个分布，损失尺度不随 K 增长；教师意见不一致时混合比"专家乘积"更宽容。

forward 关键字：

| 键 | 含义 |
|---|---|
| `teacher_logps` | K 路教师通道的列表，每路都是 response-only 形式且描述同一批 token；传单路（tensor 或列表）时直接退化为 `OPSDLoss` |
| `teacher_weights` | 长度 K 的非负权重，归一化到和为 1；`None` 时均匀 `1/K` |
| `ref_logps` | 单教师时的参考通道回退，同 OPSD |

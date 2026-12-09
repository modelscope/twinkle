# DPOMetric

`DPOMetric` 统计 DPO 偏好训练的序列级 logp、隐式奖励与偏好准确率，与 `DPOLoss` 配套挂载：

```python
from twinkle.metric import DPOMetric

model.add_metric('DPOMetric', beta=dpo_beta)
# 先用参考模型（禁用 LoRA）算一遍，再把结果随训练 forward 传入
ref_outputs = model.forward_only(inputs=dpo_batch, disable_lora=True)
model.forward_backward(inputs=dpo_batch, ref_outputs=ref_outputs.result)   # 或 ref_logps=
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `beta` | DPO 的 β，隐式奖励 = β × (策略 logp − 参考 logp)，默认 0.1 |
| `ignore_index` | 不计分的 label，默认 -100 |
| `device_mesh` / `process_group` | 跨 DP 组聚合用，见 [构建指标](Building-Metrics.md) |

## accumulate 读的关键字

| 键 | 含义 |
|---|---|
| `outputs['logps']` | 策略模型的逐 token logp，`[batch, seq_len]`；microbatch 列表会先 pad 后堆叠 |
| `inputs['labels']` | 只在 `!= ignore_index` 的位置求和，得到序列级 logp |
| `ref_logps` / `ref_outputs['logps']` | 参考模型的逐 token logp，二者给一个即可；没有时不输出奖励相关键 |

batch 必须按 `[chosen_1, rejected_1, chosen_2, rejected_2, ...]` 交错排列，批大小为奇数时报错；`[0::2]` 取 chosen，`[1::2]` 取 rejected。

## 输出

| 键 | 含义 |
|---|---|
| `logps/chosen` / `logps/rejected` | 策略模型的序列级 logp 均值 |
| `logps/ref_chosen` / `logps/ref_rejected` | 参考模型的序列级 logp 均值 |
| `rewards/chosen` / `rewards/rejected` | 隐式奖励均值 |
| `rewards/margins` | chosen 奖励 − rejected 奖励的均值 |
| `rewards/accuracies` | margin > 0 的样本对占比 |

> 各 DP rank 的统计先求和再平均（`gather_results`），与单卡训练结果一致。

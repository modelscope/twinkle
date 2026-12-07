# 文本指标

文本指标给解码后的文本打分：把预测与参考答案逐对比较。它用于评测运行的文本级评估，与 `Accuracy`（token 级，拿 logits 和 label id 比）不是一回事，同一次运行里两者的数值不可互相比较。

```python
from twinkle.metric import ExactMatch, RougeBleu

exact = ExactMatch(device_mesh=device_mesh, process_group=process_group)
exact.accumulate(predictions=[pred1, pred2], references=[ref1, ref2])   # 两个列表必须等长
result = exact.calculate()      # {'acc': 0.5}
```

`accumulate` 不读 `inputs` / `outputs`，只接收 `predictions` 与 `references` 两个等长的字符串列表；`calculate` 先用 `gather_results` 把各 DP rank 的样本对收到一起再打分，随后 `reset`。`device_mesh=None` 时只给本进程累积的样本对打分。

| 类 | 输出 |
|---|---|
| `ExactMatch` | `acc`：预测与参考完全相等的比例 |
| `RougeBleu` | `rouge-1`、`rouge-2`、`rouge-l`（F 值）与 `bleu-4`，百分比数值 |

`RougeBleu` 先用 jieba 分词，需要 `jieba`、`nltk`、`rouge` 三个包（用到时才导入）；任一侧分词后为空的样本对跳过，不记 0 分。没有样本对时返回 `{}`。

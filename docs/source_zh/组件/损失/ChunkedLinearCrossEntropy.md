# ChunkedLinearCrossEntropyLoss

当完整序列的 `[batch * seq_len, vocab_size]` logits 张量过大时，可使用 `ChunkedLinearCrossEntropyLoss` 训练带有标准线性输出头（`lm_head`）的 Transformers 因果语言模型。该损失函数基于纯 PyTorch 实现，不依赖 Liger。

## 调用方式

与 `ChunkedCrossEntropyLoss` 一样，`model.set_loss` 及 Transformers 客户端均支持传入损失函数实例，或传入类名 / 注册表键（`chunked_linear_cross_entropy`）加关键字参数：

```python
from twinkle.loss import ChunkedLinearCrossEntropyLoss

# 方式一：传入实例
model.set_loss(ChunkedLinearCrossEntropyLoss(chunk_size=1024, reduction="sum"))

# 方式二：传入类名或注册表键及关键字参数
model.set_loss("ChunkedLinearCrossEntropyLoss", chunk_size=1024, reduction="sum")
# 或：model.set_loss("chunked_linear_cross_entropy", chunk_size=1024, reduction="sum")

result = model.forward_backward(inputs=batch, task="causal_lm")
```

无需额外设置特殊任务标志。

## 与 `ChunkedCrossEntropyLoss` 的区别

- `ChunkedCrossEntropyLoss` 接收模型已经物化好的完整 `[batch * seq_len, vocab_size]` `logits`，仅在计算 `log_softmax` 和损失时按 token 块切分；完整的 `logits` 与 `grad_logits` 仍会占用显存。
- `ChunkedLinearCrossEntropyLoss` 声明了 `fused_lm_head = True`。在 Transformers 的 `causal_lm` 训练路径下，它直接接收 `hidden_states` 和 `lm_head` 模块，每次最多投影 `chunk_size` 个 token 行，并在反向传播时重算每个分块，自始至终不会物化完整序列的词表 logits。
- 参数与行为差异：`ChunkedLinearCrossEntropyLoss` 默认 `chunk_size=1024`、`reduction="sum"`，而 `ChunkedCrossEntropyLoss` 中 `chunk_size` 为必填且默认 `reduction="mean"`；此外 `ChunkedLinearCrossEntropyLoss` 不支持 `dft`，且在融合路径下由于没有完整 `logits`，会跳过 `Accuracy` 指标的累计。

## 参数说明

- `chunk_size`（`int`，默认 `1024`）：每次投影的最大 token 行数。减小 `chunk_size` 可进一步降低显存占用，但会增加线性投影的调用次数。
- `ignore_index`（`int`，默认 `-100`）：除 `-100` 外额外忽略的标签 ID。
- `reduction`（`str`，默认 `"sum"`）：`"sum"` 返回总损失与有效 token 数用于 Twinkle 训练归一化；`"mean"` 返回有效 token 的平均损失。
- `label_smoothing`（`float`，默认 `0.0`）：标签平滑系数，取值范围 `[0, 1]`。
- `softcap`（`float | None`，默认 `None`）：可选的正数 tanh logits 上限。若模型本身已对 logits 做过 cap，请勿重复设置。
- `skip_ignored_tokens`（`bool`，默认 `True`）：是否跳过标签为 `-100` 或 `ignore_index` 的 token 行，避免无效投影。

## 行为与限制

- 若输出头可训练，仍需保留完整的权重梯度累加器；若输出头冻结，则不需要。
- Twinkle 模板已完成标签右移。该损失会忽略 `-100`（Twinkle 的填充/掩码值）及配置的 `ignore_index`。
- `loss_scale` 会乘以每个 token 的损失，但不改变归一化分母。
- 融合路径假设模型不会对线性输出头的结果做额外变换。若模型配置了 `final_logit_softcapping`、`logits_scaling` 或 `logit_scale`（如 Gemma、Granite、Cohere 等），说明模型在输出头之后还会变换 logits，此时 forward 会抛出 `ValueError`，而不是算出错误的 loss。这类模型请使用 `CrossEntropyLoss`。
- 若请求了真实 `logits` 或依赖它们的输出字段（`logits`、`logps`、`entropies`、`values` 或采样重放 sampling replay），前向会回退到普通物化路径，此时无法获得显存节省。序列并行（SP）仍会聚合损失输入，但在融合路径下聚合的是隐藏状态而非词表 logits。
- 融合路径使用输出头权重的数据类型进行投影，仅支持一阶梯度。它不适用于**在输出头本身上**应用 LoRA 或其他自定义计算的场景，也不支持可训练的 ZeRO-3 输出头。

完整构造定义请参考 [实现源码](../../../../src/twinkle/loss/chunked_linear_cross_entropy.py)。

# 模型输出

`ModelOutput` 是模型 `forward` 的返回，`LossOutput` 是损失函数的返回，都是 `TypedDict`。

```python
OutputType = Union[np.ndarray, torch.Tensor, List[Any], float]

class ModelOutput(TypedDict, total=False):
    logits: Optional[OutputType]
    loss: Optional[OutputType]
    logps: Optional[OutputType]
    values: Optional[OutputType]
    num_tokens: Optional[OutputType]
    embeddings: Optional[OutputType]
    routed_experts: Optional[OutputType]
    channel_loss: dict[str | None, OutputType] | None
    field_frames: Dict[str, str]
    episode_ids: List[str]
    response_token_ids: List[List[int]]
    tokenizer_fingerprint: Optional[str]

class LossOutput(TypedDict, total=False):
    loss: Optional[OutputType]
    num_tokens: Optional[OutputType]
    channel_loss: dict[str | None, OutputType] | None
```

| 字段 | 含义 |
|---|---|
| `logits` | 模型输出的 logits，`[B, T, V]`，与 `labels` 配合算 loss |
| `loss` | 模型或损失函数算出的损失；分布式训练按 `num_tokens` 做全局平均 |
| `logps` | 每个 token 取 `labels` 对应 token 的 log 概率 |
| `num_tokens` | `loss` 对应的 token 分母 |
| `values` | critic 模型输出的逐 token 价值 |
| `embeddings` | embedding 任务的池化输出 |
| `routed_experts` | MoE 各 token 路由的专家 |
| `channel_loss` | 按 `InputFeature.channel` 分组的损失，键为通道名，`None` 为整体 |

`field_frames`、`episode_ids`、`response_token_ids`、`tokenizer_fingerprint` 只在请求 `output_frame='response'` 时出现：`field_frames` 声明每个字段是 `response`（按响应 token）、`sequence`（按输入 token）还是 `row`（按样本）帧，`episode_ids` 与 `response_token_ids` 给出每个响应行所属的轨迹与对齐的 token。`select_model_output(value, indices, batch_size)` 按行下标选取这些字段并保留元信息。

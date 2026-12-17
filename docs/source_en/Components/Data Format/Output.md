# Model Output

`ModelOutput` is the return value of the model's `forward`, and `LossOutput` is the return value of the loss function. Both are `TypedDict`s.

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

| Field | Meaning |
|---|---|
| `logits` | The logits output by the model, `[B, T, V]`; used with `labels` to compute loss |
| `loss` | The loss computed by the model or the loss function; in distributed training, globally averaged by `num_tokens` |
| `logps` | For each token, the log probability of the token given by `labels` |
| `num_tokens` | The token denominator corresponding to `loss` |
| `values` | The per-token values output by the critic model |
| `embeddings` | The pooled output of an embedding task |
| `routed_experts` | The experts each token of an MoE model is routed to |
| `channel_loss` | Loss grouped by `InputFeature.channel`; the key is the channel name, and `None` is the overall value |

`field_frames`, `episode_ids`, `response_token_ids`, and `tokenizer_fingerprint` appear only when `output_frame='response'` is requested: `field_frames` declares whether each field is in the `response` (per response token), `sequence` (per input token), or `row` (per sample) frame; `episode_ids` and `response_token_ids` give the trajectory each response row belongs to and the aligned tokens. `select_model_output(value, indices, batch_size)` selects these fields by row index and keeps the metadata.

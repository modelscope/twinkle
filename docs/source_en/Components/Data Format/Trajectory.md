# Trajectory

`Trajectory` is Twinkle's sample carrier: a trajectory starts from a row of the dataset, is encoded by the template into the model input, and after rollout additionally carries the numeric fields of sampling and training. It inherits from `InputFeature`, and all fields are optional.

```python
class Trajectory(InputFeature, total=False):
    # Conversation part
    messages: List[Message]
    tools: List[Tool]
    user_data: List[Tuple[str, str]]
    images: Optional[List[Any]]
    videos: Optional[List[Any]]
    audios: Optional[List[Any]]
    prompt: Optional[str]
    # Encoding and identity
    engine_input_ids: List[int]
    reasoning_started: bool
    episode_id: str
    group_key: Any
    policy_version: int
    role: str
    # Response frame (length equals len(response_token_ids))
    response_token_ids: List[int]
    response_positions: List[int]
    tokenizer_fingerprint: Optional[str]
    rollout_logps: List[float]
    rollout_topk_ids: List[List[int]]
    rollout_topk_logps: List[List[float]]
    sampling_masks: InputType
    rewards: Dict[str, Any]
    advantages: List[float]
    returns: List[float]
    old_logps: List[float]
    ref_logps: List[float]
    old_values: List[float]
    teacher_logps: List[float]
    teacher_ids: List[str]
    # Facts
    truncated: bool
    stop_reason: Any
    turns: int
```

## Three Groups of Fields

- **Conversation fields** (`CONVERSATION_FIELDS`): `messages`, `tools`, `user_data`, `images`, `videos`, `audios`, `prompt`. The output of the dataset's `map` needs only this group; when another model (a reward model, a judge) re-encodes with its own template, it also takes only this group (`conversation(traj)`).
- **Encoding fields**: the output of `Template`, that is, the fields of `InputFeature` (`input_ids`, `attention_mask`, `position_ids`, `labels`, `completion_mask`, etc.) plus `engine_input_ids` (the prompt tokens sent to the inference engine) and `tokenizer_fingerprint`.
- **Response frame fields** (`RESPONSE_FRAME_FIELDS`): `response_token_ids`, `rollout_logps`, `rollout_topk_ids`, `rollout_topk_logps`, `ref_logps`, `old_logps`, `teacher_logps`, `advantages`, `returns`, `old_values`, `sampling_masks`. Their lengths all equal the response width `len(response_token_ids)`; `assert_response_frame(traj, field)` checks this. GRPO's scalar advantage is broadcast to per-token by the producer. `response_positions` is likewise aligned to the response frame (it is not in the checked set); it indexes the shifted-left `labels`, so `labels[positions]` gives the response tokens.

Row-level facts (`rewards`, `episode_id`, `group_key`, `policy_version`, `role`, `truncated`, `stop_reason`, `turns`) are not token frames. `rewards` holds only the named entries written by the rollout itself (such as `env`, `check`); scorer columns (`orm` / `baseline`) and PRM segment information are put by `StreamingDriver` in the delivered `facts` and are not written back to the trajectory.

Teacher routing and privileged-view columns (`teacher_prompt`, `teacher_images`, `teacher_ids`) are row-level metadata. `teacher_logps` is a response-frame field: one value per trainable response token, aligned with `response_token_ids`.

## user_data

`user_data` is a list of `(key, json string)` pairs, not a dict: a dict cannot be written into PyArrow (the struct schema would differ between shards), the read function recognizes only the packed form, and passing a dict directly to `user_data_get` raises a `TypeError`. Use the helpers to read and write:

```python
from twinkle.data_format import attach_user_data, user_data_get, ground_truth

traj = attach_user_data(traj, ground_truth='42', intent='math')   # Merge into user_data; returns a new dict
label = user_data_get(traj.get('user_data'), 'ground_truth', default=None)
gold = ground_truth(traj, key='ground_truth')                    # Read user_data first, then the flattened column of the same name
```

`pack_user_data(mapping)` builds the whole `user_data` from a plain mapping; `pack_value(value)` encodes one value into a JSON string.

## Other Helpers

| Function | Purpose |
|---|---|
| `last_assistant_text(traj)` | The text of the last assistant message; for multimodal content it takes the text parts. This is what reward functions score |
| `msg_content_text(msg)` | Extracts the plain text from the three forms of content: `str` / list of parts / dict |
| `copy_trajectory(traj)` | Deep-copies the mutable containers; media and tensors are shared. Used when one prompt generates several candidates |
| `conversation(traj)` | Keeps only the conversation fields and drops the encoding of a given model |
| `validate_trajectory(traj)` | Validates the response contract of a completed trajectory (response frame lengths, the correspondence between `response_positions` and `labels`, etc.); unencoded data rows pass directly |
| `trainable_runs(encoded)` | List of token ranges where `labels != -100` (and `completion_mask` is true) |
| `turn_token_spans(encoded)` | Token range generated by the assistant in each turn of a multi-turn trajectory |

## Preference Data

The preprocessors of preference alignment training such as DPO return `{'positive': List[Trajectory], 'negative': List[Trajectory]}`.

Data flow: raw dataset → `map` into `Trajectory` → `Template.encode` into `InputFeature` fields, which are merged into the same `Trajectory`.


# 轨迹

`Trajectory` 是 Twinkle 的样本载体：一条轨迹从数据集的一行开始，经模板编码得到模型输入，rollout 后再附带采样与训练的数值字段。它继承 `InputFeature`，所有字段都是可选的。

```python
class Trajectory(InputFeature, total=False):
    # 对话部分
    messages: List[Message]
    tools: List[Tool]
    user_data: List[Tuple[str, str]]
    images: Optional[List[Any]]
    videos: Optional[List[Any]]
    audios: Optional[List[Any]]
    prompt: Optional[str]
    # 编码与身份
    engine_input_ids: List[int]
    reasoning_started: bool
    episode_id: str
    group_key: Any
    policy_version: int
    role: str
    # 响应帧（长度等于 len(response_token_ids)）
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
    multi_teacher_logps: List[List[float]]
    teacher_ids: List[str]
    teacher_weights: List[float]
    # ARQ-PPO turn 帧（长度等于该 segment 的 assistant turn 数）
    arq_turn_rewards: List[float]
    arq_turn_dones: List[bool]
    arq_old_v_values: List[float]
    arq_old_q_values: List[float]
    arq_v_targets: List[float]
    arq_q_targets: List[float]
    arq_turn_advantages: List[float]
    # 事实
    truncated: bool
    is_final_segment: bool
    stop_reason: Any
    turns: int
```

## 三组字段

- **对话字段**（`CONVERSATION_FIELDS`）：`messages`、`tools`、`user_data`、`images`、`videos`、`audios`、`prompt`。数据集 `map` 的输出只需这一组；另一个模型（奖励模型、judge）用自己的模板重新编码时也只取这一组（`conversation(traj)`）。
- **编码字段**：`Template` 的输出，即 `InputFeature` 的字段（`input_ids`、`attention_mask`、`position_ids`、`labels`、`completion_mask` 等）加上 `engine_input_ids`（送推理引擎的 prompt token）与 `tokenizer_fingerprint`。
- **响应帧字段**（`RESPONSE_FRAME_FIELDS`）：`response_token_ids`、`rollout_logps`、`rollout_topk_ids`、`rollout_topk_logps`、`ref_logps`、`old_logps`、`teacher_logps`、`advantages`、`returns`、`old_values`、`sampling_masks`。长度一律等于响应宽度 `len(response_token_ids)`，`assert_response_frame(traj, field)` 校验这一点；GRPO 的标量优势由生产者广播成逐 token。`response_positions` 同样按响应帧对齐（不在校验集合内），索引左移后的 `labels`，`labels[positions]` 即响应 token。

行级事实（`rewards`、`episode_id`、`group_key`、`policy_version`、`role`、`truncated`、`is_final_segment`、`stop_reason`、`turns`）不是 token 帧。`is_final_segment` 让 `segment_policy='collect'` 的多行 episode 只在最后一行计一次终局奖励。`rewards` 只放 rollout 自己写的命名条目（如 `env`、`check`）；scorer 列（`orm` / `baseline`）与 PRM segment 信息由 `StreamingDriver` 放在交付的 `facts` 里，不写回轨迹。

## user_data

`user_data` 是 `(key, json字符串)` 对的列表，不是 dict：dict 写不进 PyArrow（各分片的 struct schema 会不一致），读取函数只认打包后的形式，直接传 dict 给 `user_data_get` 会抛 `TypeError`。用 helper 读写：

```python
from twinkle.data_format import attach_user_data, user_data_get, ground_truth

traj = attach_user_data(traj, ground_truth='42', intent='math')   # 合并写入，返回新 dict
label = user_data_get(traj.get('user_data'), 'ground_truth', default=None)
gold = ground_truth(traj, key='ground_truth')                    # 先读 user_data，再读平铺的同名列
```

`pack_user_data(mapping)` 从普通 mapping 构造整个 `user_data`；`pack_value(value)` 把一个值编码成 JSON 字符串。

## 其他 helper

| 函数 | 作用 |
|---|---|
| `last_assistant_text(traj)` | 最后一条 assistant 消息的文本，多模态 content 取其 text 部分；奖励函数打分的就是它 |
| `msg_content_text(msg)` | 从 `str` / part 列表 / dict 三种 content 中取纯文本 |
| `copy_trajectory(traj)` | 深拷贝可变容器，媒体与 tensor 共享；一个 prompt 生成多个候选时用 |
| `conversation(traj)` | 只保留对话字段，去掉某个模型的编码 |
| `validate_trajectory(traj)` | 校验已完成轨迹的响应契约（响应帧长度、`response_positions` 与 `labels` 的对应等）；未编码的数据行直接通过 |
| `trainable_runs(encoded)` | `labels != -100`（且 `completion_mask` 为真）的 token 区间列表 |
| `turn_token_spans(encoded)` | 多轮轨迹每轮 assistant 生成的 token 区间 |

## 偏好数据

DPO 等偏好对齐训练的预处理器返回 `{'positive': List[Trajectory], 'negative': List[Trajectory]}`。

数据流：原始数据集 → `map` 成 `Trajectory` → `Template.encode` 成 `InputFeature` 字段并入同一条 `Trajectory`。

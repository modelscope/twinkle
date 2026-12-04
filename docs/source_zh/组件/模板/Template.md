
# Template

`Template` 把 `Trajectory` 渲染成模型输入：用 processor 的 chat template 把 `messages` 与 `tools` 渲染成文本并分词，整理多模态媒体，生成 `labels`、`position_ids`、`attention_mask` 等训练字段。纯文本模型用基类即可；多模态与特殊编码协议的模型有子类，见 [模板对应关系](DeepSeekV4Template.md)。

```python
from twinkle.template import Template

template = Template(model_id='Qwen/Qwen3.5-4B', max_length=2048, truncation_strategy='left')
row = template.encode(trajectory)                      # 训练：带 labels
prompt = template.encode_prompt(trajectory, backend='vllm')   # 推理：以 assistant 开头结尾
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `model_id` | 含 tokenizer 或 processor 的模型 ID / 本地路径；`None` 时取 `processor.name_or_path`；二者都无则报错。只下载 processor 相关文件，不下载权重 |
| `use_chat_template` | 是否用 `apply_chat_template`。`False` 用于预训练场景，直接拼接文本 |
| `max_length` | 单样本最大长度。`None` 时取 processor 的 `max_model_len`，再退到模型 config 的 `max_position_embeddings` |
| `truncation_strategy` | 超长处理：`raise` 抛错；`left` / `right` 从左 / 右截断；`split` 切成多个 `max_length` 片段（不支持多模态、`LazyDataset`、`IterablePackingDataset` 与偏好样本）；`delete` 单条 `encode` 抛 `MaxLengthError`，`batch_encode` 丢弃该样本 |
| `default_system` | 数据没有 system 消息时补的默认 system |
| `enable_thinking` | 思考模式开关，`None` 取类属性 `default_enable_thinking`（基类为 `False`）。决定 `reasoning_content` 如何渲染与解码 |
| `media_types` | 支持的媒体类型 `{'image', 'video', 'audio'}` 子集，不传由 processor 推断 |
| `processor` | 已构造的 processor / tokenizer，传入则不再加载 |
| `preserve_thinking` | 多轮对话中是否保留历史 assistant 的思考段 |
| `padding_side` | `left` / `right`，供 `finalize_batch` 做批处理时使用 |
| `**kwargs` | 传给 `AutoProcessor` / `AutoTokenizer` 的 `from_pretrained`，`trust_remote_code` 默认取 `TWINKLE_TRUST_REMOTE_CODE` |

编码流水线分三段：预处理（`_add_default_system` → `_to_standard_reasoning_content` → `_build_standard_messages`）、编码（`_encode_messages`，聊天模板或预训练拼接）、后处理（`_check_max_length` → `_add_attention_fields` → `_roll_labels`）。子类按需覆盖各段，`pre_pipeline_names` / `post_pipeline_names` 可在类级别替换。

## 编码意图

`encode` 的行为由 `EncodeIntent(add_generation_prompt, with_labels, expand_media)` 决定，预定义四种：

| 意图 | 含义 |
|---|---|
| `TRAIN` | 不加生成前缀，带 `labels`，展开媒体 token。`encode()` 不传 `intent` / `add_generation_prompt` 时默认 |
| `INFER` | 追加 assistant 生成前缀，不带 `labels`。`add_generation_prompt=True` 时 |
| `ENGINE` | 同 `INFER` 但不展开媒体 token，媒体由推理引擎自己处理 |
| `SCORE` | 不加前缀、不带 `labels`，允许以 user 结尾的前缀。`encode_prompt(..., add_generation_prompt=False)` 用于给 prompt 打分 |

`with_labels=True` 与 `add_generation_prompt=True` 互斥：开放的生成前缀没有可监督的回答。`labels` 只左移一次，末位填 `-100`；`loss_scale` / `completion_mask` 存在时同步移位。多模态轨迹同时保留训练用 `input_ids`（媒体 token 已展开）与 serving 用 `engine_input_ids`；纯文本轨迹没有 `engine_input_ids` 时复用 `input_ids`。

## 方法

```python
encode(sample=None, add_generation_prompt=None, *, intent=None, engine='vllm', return_length=False, **kwargs)
batch_encode(trajectories, add_generation_prompt=None, *, intent=None, engine='vllm', return_length=False, **kwargs)
```

- `encode` 返回一条 `InputFeature`（字段并入 `Trajectory`）；`truncation_strategy='split'` 时返回列表。偏好样本（`PreferenceSample` / `KTOSample` 或 `{'chosen': ..., 'rejected': ...}`）两侧分别编码，返回同形状的 dict，每侧必须恰有一条结果。
- `engine`：`vllm` / `sglang` / `lmdeploy` / `transformers`，决定特殊 token 的渲染方式。
- `batch_encode` 接受行列表或列存 dict（`datasets.map(batched=True)` 的形式），返回平铺 list 或等长的列存 dict；`truncation_strategy='delete'` 时丢弃抛 `MaxLengthError` 的样本，其他策略下该异常继续抛出。
- `return_length=True` 额外写入 `length` 字段，`PackingDataset` 装箱需要它。

```python
encode_prompt(sample, *, backend='vllm', add_generation_prompt=True) -> Trajectory
append_completion(prompt, tokens, *, appended_as='completion', tool_calls=None, message=None) -> Trajectory
```

- `encode_prompt`：给采样用的 prompt，只允许一条未切分的结果；`add_generation_prompt=False` 走 `SCORE` 并写入 `reasoning_started`（prompt 是否以思考开头）。
- `append_completion`：把实际生成的 `tokens` 追加到 `prompt` 后面，返回带结构化 assistant 消息的新轨迹，不重新编码已采样的历史。`message` 是这些 token 已解码的形式，外部 API 用自己的文本回答时传入，跳过解码。多轮 rollout 逐轮调用它。

```python
check(trajectory) -> Optional[Trajectory]          # 能编码则返回原轨迹，否则 None 并记 warning
batch_check(trajectories) -> List[Optional[Trajectory]]
format_trajectory(trajectory, add_default_system=False)   # 只跑预处理，不编码
```

```python
decode_message(token_ids, *, context=None, structured_calls=None, **kwargs) -> DecodedResponse
decode_response(token_ids, *, context=None, **kwargs) -> DecodedResponse   # 等于 first_token=True 的 decode_message
decode(token_ids, *, context=None, **kwargs)                                # 不带 context：tokenizer.decode 返回文本
batch_decode(token_ids, **kwargs) -> List[str]
parse_tool_call(decoded) -> list[dict]            # 用注册的工具调用解析器从文本解析 tool_calls
```

`DecodedResponse` 是共享的结构化解码结果：正文、`reasoning_content`、`tool_calls`、`finish_reason` 等。`context`（`DecodeContext`）携带是否解析工具调用、`reasoning_started`、可用 `tools` 与是否跳过特殊 token；同一段历史多轮解码时复用同一个 context。

```python
prepare_row(row)                # 给缺少 position_ids 的编码行补齐 attention / position 字段
collate_media(rows)             # 把一批行的媒体合并成 MediaBundle
finalize_batch(inputs)         # 批处理前的最后整理，基类原样返回，子类按 padding_side 覆盖
bind_model(model)               # 绑定模型，供 _post_encode / pre_forward_hook 使用
replace(**overrides)            # 只接受 max_length 与 truncation_strategy，复制出一个新模板
```

## 注册与远程

进程内组件的 `set_template` 接受模板实例、子类或注册名称；`Dataset.set_template('Qwen3_5Template', **kwargs)` 按名称构造。远程 client 只传注册名称与构造配置，类和实例不跨 HTTP 传递；swift 侧的模板经 worker 启动 hook 以 `SwiftTemplate` 名称注册，名称未注册时直接报错，不回退到基类。

> Template 不能用函数代替。需要新的编码逻辑时继承 `Template`：纯文本模型通常只需基类，它用 `tokenizer.apply_chat_template` 编码。

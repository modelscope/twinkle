
# Evaluator

`Evaluator` 把一个 Twinkle sampler 或 `API` 客户端接到 EvalScope 的 Native runner 上评测：数据集、AgentLoop、工具、Judge、缓存、指标和报告由 EvalScope 负责，Twinkle 只做被评测模型的适配。评测流程见 [Agentic 评测](../../使用指引/Agentic评测.md)。

```python
from twinkle_agentic.evaluator import Evaluator

# 评测一个 OpenAI 协议客户端
reports = Evaluator(
    api=OpenAI(model='qwen-plus', api_key='...', base_url='https://example.com/v1'),
    datasets=['gsm8k', 'bfcl_v4'],
    task_config={'generation_config': {'temperature': 0.0}},
).run()

# 评测一个本地 sampler
reports = Evaluator(
    sampler=sampler,
    datasets=['gsm8k'],
    template=template,
    sampler_kwargs={'adapter_uri': 'twinkle://my-adapter'},
    task_config={'limit': 100, 'generation_config': {'max_tokens': 2048}},
).run()
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `datasets` | EvalScope 数据集名的非空列表 |
| `sampler` / `api` | 二选一。`sampler` 是任何实现 `sample(inputs, sampling_params=..., **kwargs) -> sequences` 的对象；`api` 须是 `twinkle_agentic.protocol.base.API` 实例 |
| `model_id` | 模型名。不传时依次取 `sampler.model_id`、`api.model`、`api.model_name`；都取不到报错 |
| `template` | sampler 路径使用的 `Template`，特殊 token 解码与 `parse_tool_call` 读它的 tokenizer；不传取 `sampler.template` |
| `sampler_kwargs` | 每次 `sampler.sample(...)` 的额外关键字参数，如 `adapter_uri` |
| `sampler_batch_size` | 微批大小，默认取 `task_config.eval_batch_size`（8） |
| `sampler_batch_wait_ms` | 凑批等待的毫秒数，默认 5.0 |
| `task_config` | 透传给 EvalScope `TaskConfig` 的其余字段 |

`task_config` 不能设置 Twinkle 自己接管的字段：`model`、`model_id`、`datasets`、`eval_type`、`eval_backend`、`model_task`、`api_url`、`api_key`、`model_args`。`template`、`sampler_kwargs` 与两个批参数只对 sampler 路径有意义，传 `api` 时同时传它们报错。构造期的配置错误抛 `EvaluatorConfigError`（`ValueError` 子类）。

## run

`run()` 固定设置 `eval_type=EvalType.CUSTOM`、`eval_backend=EvalBackend.NATIVE`、`model_task='text_generation'`，原样返回 EvalScope 的 `dict[str, Report]`。一个实例只能运行一次；重复调用抛 `RuntimeError`。

- `resolved_task_config`：实际构建的 `TaskConfig`。
- `output_dir`：EvalScope 创建输出目录后的 `work_dir`。

未安装 EvalScope 时 `run()` 抛 `ImportError`，安装方式为 `pip install 'twinkle-kit[eval]'`。

## 两条路径的行为

### API 路径

每个 EvalScope 请求转成 `Trajectory`（`system` / `user` / `assistant` / `tool` 四种 role，`tool_calls` 与 `tool_call_id` 原样保留）后调用 `api(trajectory, sampling_params, **overrides)`。`OpenAI` 实例额外接收 `timeout`、`frequency_penalty`、`logit_bias`、`reasoning_effort`、`extra_body` 等 OpenAI 字段与 `tool_choice`；`tool_choice='any'` 映射为 `'required'`，指定函数名映射为 `{'type': 'function', 'function': {'name': ...}}`。

`repetition_penalty` 无法精确映射到 OpenAI 协议：需在 `extra_body` 里传同一个值，否则报 `UnsupportedCapabilityError`。

### Sampler 路径

- 连续批处理的 sampler（vLLM、SGLang，`sample` 带 `_enable_continous_work` 标记）：每条轨迹单独调用 `sampler.sample([trajectory], ...)`，由引擎在内部合批。
- 其他 sampler（如 transformers）：经 `SamplerBatcher` 合并请求。采样参数与 `sampler_kwargs` 完全相同的请求合成一个物理批，最多 `sampler_batch_size` 条，最多等待 `sampler_batch_wait_ms`；批大小不足 `data_parallel_width(sampler.device_mesh)` 时重复最后一条输入补齐。一个物理批失败则整批请求收到 `SamplerBatchError`。
- 响应取 `sequences`；`stop_reason` 为 `abort` / `error` 时抛 `BackendContractError`。assistant 消息优先取 `new_input_feature.messages[-1]` 的结构化结果（含 `tool_calls`），否则用 `decoded` 文本。有工具但响应没有结构化 `tool_calls` 时调用 `template.parse_tool_call(decoded)` 解析；没有该方法的模板报 `UnsupportedCapabilityError`。
- `top_logprobs` 需要 `logprobs=True`，并要求序列带 `tokens` 与对齐的 `logprobs`，用 `template.decode` 还原 token。

## 能力边界

content part 支持 `text`、`reasoning`、`image`、`video`、`audio`：API 路径把三种媒体透传给 OpenAI 兼容服务（音频接受 WAV 与 MP3，裸 Base64 自动包装为 data URI）；sampler 路径的 `image`/`video` 取决于 `template.media_types` 是否支持，`audio` 一律不支持。视频只接受整段，指定 `start`、`end`、`fps` 报错；同一条 user 消息不能混合 `reasoning` 与媒体。

以下情况在评测前报 `UnsupportedCapabilityError`，不会静默近似或忽略：流式；不支持的 content part 类型；显式写了适配器不支持的 generation 字段（sampler 路径只支持 `max_tokens`、`seed`、`stop_seqs`、`temperature`、`top_k`、`top_p`、`repetition_penalty`、`n`、`logprobs`、`top_logprobs`）；带工具的评测要求 `generation_config.n == 1`，sampler 路径的 `tool_choice` 只接受 `'auto'` / `'none'`。

`BackendContractError`（`RuntimeError` 子类）表示 sampler 或 API 返回了不合约的值：空 choices、`tool_calls` 不是序列、arguments 不是 JSON 对象等。

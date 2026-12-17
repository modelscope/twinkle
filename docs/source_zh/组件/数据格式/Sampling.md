
# 采样参数与采样输出

`SamplingParams` 描述怎样解码，`SampleResponse` 是采样结果；`PoolingParams` / `PoolingResponse` 是池化前向（`sampler.encode`）的对应物。

## SamplingParams

```python
@dataclass
class SamplingParams:
    max_tokens: Optional[int] = None           # None 取 DEFAULT_MAX_TOKENS = 2048
    seed: Optional[int] = None
    stop: Union[str, Sequence[str], Sequence[int], None] = None
    include_stop_str_in_output: bool = False
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    logprobs: Optional[int] = None
    prompt_logprobs: Optional[int] = None
    num_samples: int = 1
```

- `stop`：字符串、字符串序列或 token id 序列。`include_stop_str_in_output=True` 把命中的停止串保留在输出里，工具调用以 ```` ``` ```` 作为停止串时需要这样，否则每轮训练数据都以未闭合的代码块结尾。
- `temperature`：0 表示贪心。`top_k=-1` 不启用；`top_p` 须在 `(0, 1]`。
- `logprobs` / `prompt_logprobs`：每个生成 token / 每个 prompt token 返回的候选数。
- `num_samples`：每个 prompt 的生成数。
- `max_tokens=0` 只对 prompt 打分，不追加 assistant 消息。

构造时校验 `temperature`、`top_p`、`top_k`、`logprobs` 的取值范围。

### 转换方法

```python
params = SamplingParams(num_samples=4, logprobs=1, prompt_logprobs=0)
params.to_vllm()                              # vLLM SamplingParams
params.to_sglang()                            # sglang 的 sampling_params dict：max_new_tokens / sampling_seed，stop token id 与字符串分开
params.to_transformers(tokenizer=tokenizer)   # generate() 的 kwargs，do_sample = temperature > 0
SamplingParams.from_dict(d)                   # 从同形 dict 构造，忽略未知键
```

sglang 的 `logprobs` / `prompt_logprobs` 不走采样参数，而在每次 `generate()` 调用时传入。

## SampleResponse

`sampler.sample(...)` 为每个输入返回一个 `SampleResponse`，其 `sequences` 含 `num_samples` 个 `SampledSequence`：

```python
@dataclass
class SamplingMask:
    token_ids: list[int]
    offsets: list[int]

@dataclass
class SampledSequence:
    stop_reason: StopReason
    tokens: list[int]
    logprobs: Optional[list[list[tuple[int, float]]]] = None
    decoded: str = None
    new_input_feature: Optional[Trajectory] = None
    routed_experts: Any = None
    sampling_masks: Optional[SamplingMask] = None

@dataclass
class SampleResponse:
    sequences: Sequence[SampledSequence]
    prompt_token_ids: Optional[list[int]] = None
    prompt_logprobs: Optional[list[Optional[float]]] = None
    topk_prompt_logprobs: Optional[list[Optional[list[tuple[int, float]]]]] = None
```

- `seq.tokens` 是生成的 token ID，`decoded` 是解码文本，`stop_reason` 为 `length`、`stop`、`abort` 或 `error`。
- 请求 `logprobs=k` 后，`seq.logprobs[i]` 是第 `i` 个生成 token 的 `[(token_id, logprob), ...]` 候选（最多 k 个）。`prompt_logprobs` 对 prompt token，`topk_prompt_logprobs` 带候选。
- `new_input_feature`：带模板的采样器返回的完整轨迹，包含 prompt、生成消息与训练特征（`response_token_ids`、`rollout_logps` 等，见 [Trajectory](Trajectory.md)）。`token_only=True` 时不生成。
- `sampling_masks`：多轮工具调用下每轮生成的 token 位置，`routed_experts`：MoE 路由结果。

```python
from twinkle.data_format import SamplingParams

params = SamplingParams(max_tokens=512, temperature=0.7, top_p=0.9, num_samples=4, logprobs=1)
responses = sampler.sample(trajectories, sampling_params=params)
for response in responses:
    for seq in response.sequences:
        print(seq.decoded or sampler.decode_response(seq.tokens))
```

## PoolingParams / PoolingResponse

```python
@dataclass
class PoolingParams:
    task: str = 'embed'              # 'embed' 或 'classify'
    use_activation: bool = False     # 对分数应用激活（cross-encoder 用 sigmoid，分类用 softmax）
    is_cross_encoder: bool = False   # (query, document) 相关性打分；sglang 据此接收文本对而非 token ids
    dimensions: Optional[int] = None # 截断 embedding（Matryoshka）
    normalize: bool = False          # L2 归一化

@dataclass
class PoolingResponse:
    data: list[float]                # embed：向量；classify：各类分数，cross-encoder 为单个分值
    task: str = 'embed'
    prompt_token_ids: Optional[list[int]] = None
```

`to_vllm()` 只传已安装 vLLM 版本接受的字段；`from_dict` 忽略未知键。只有 vLLM、SGLang 的采样器支持池化。

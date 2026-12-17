# Sampling Parameters and Sampling Output

`SamplingParams` describes how to decode, and `SampleResponse` is the sampling result; `PoolingParams` / `PoolingResponse` are the counterparts for the pooling forward (`sampler.encode`).

## SamplingParams

```python
@dataclass
class SamplingParams:
    max_tokens: Optional[int] = None           # None takes DEFAULT_MAX_TOKENS = 2048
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

- `stop`: a string, a sequence of strings, or a sequence of token ids. `include_stop_str_in_output=True` keeps the matched stop string in the output. Tool calls need this when ```` ``` ```` is the stop string; otherwise every turn of training data ends with an unclosed code block.
- `temperature`: 0 means greedy. `top_k=-1` disables top-k; `top_p` must be in `(0, 1]`.
- `logprobs` / `prompt_logprobs`: the number of candidates returned per generated token / per prompt token.
- `num_samples`: the number of generations per prompt.
- `max_tokens=0` only scores the prompt and appends no assistant message.

The value ranges of `temperature`, `top_p`, `top_k`, and `logprobs` are validated at construction.

### Conversion Methods

```python
params = SamplingParams(num_samples=4, logprobs=1, prompt_logprobs=0)
params.to_vllm()                              # vLLM SamplingParams
params.to_sglang()                            # sglang sampling_params dict: max_new_tokens / sampling_seed, stop token ids and strings kept separate
params.to_transformers(tokenizer=tokenizer)   # kwargs for generate(), do_sample = temperature > 0
SamplingParams.from_dict(d)                   # Build from a dict of the same shape; unknown keys are ignored
```

sglang's `logprobs` / `prompt_logprobs` do not go through the sampling parameters; they are passed in at each `generate()` call.

## SampleResponse

`sampler.sample(...)` returns one `SampleResponse` per input, whose `sequences` contains `num_samples` `SampledSequence`s:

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

- `seq.tokens` is the generated token IDs, `decoded` is the decoded text, and `stop_reason` is `length`, `stop`, `abort`, or `error`.
- After `logprobs=k` is requested, `seq.logprobs[i]` is the `[(token_id, logprob), ...]` candidates (at most k) for the `i`-th generated token. `prompt_logprobs` is for the prompt tokens; `topk_prompt_logprobs` comes with candidates.
- `new_input_feature`: the complete trajectory returned by a sampler with a template, containing the prompt, the generated message, and the training features (`response_token_ids`, `rollout_logps`, etc.; see [Trajectory](Trajectory.md)). Not produced when `token_only=True`.
- `sampling_masks`: the token positions generated in each turn under multi-turn tool calling; `routed_experts`: the MoE routing result.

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
    task: str = 'embed'              # 'embed' or 'classify'
    use_activation: bool = False     # Apply an activation to the scores (sigmoid for cross-encoder, softmax for classify)
    is_cross_encoder: bool = False   # (query, document) relevance scoring; sglang receives text pairs instead of token ids for this
    dimensions: Optional[int] = None # Truncate the embedding (Matryoshka)
    normalize: bool = False          # L2 normalization

@dataclass
class PoolingResponse:
    data: list[float]                # embed: the vector; classify: per-class scores, a single score for cross-encoder
    task: str = 'embed'
    prompt_token_ids: Optional[list[int]] = None
```

`to_vllm()` passes only the fields accepted by the installed vLLM version; `from_dict` ignores unknown keys. Only the vLLM and SGLang samplers support pooling.

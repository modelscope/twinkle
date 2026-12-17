
# Evaluator

`Evaluator` connects a Twinkle sampler or `API` client to EvalScope's Native runner for evaluation: EvalScope takes care of datasets, AgentLoop, tools, Judge, caching, metrics, and reports, and Twinkle only adapts the model under evaluation. See [Agentic evaluation](../../Usage%20Guide/Agentic-Evaluator.md) for the evaluation flow.

```python
from twinkle_agentic.evaluator import Evaluator

# Evaluate an OpenAI-protocol client
reports = Evaluator(
    api=OpenAI(model='qwen-plus', api_key='...', base_url='https://example.com/v1'),
    datasets=['gsm8k', 'bfcl_v4'],
    task_config={'generation_config': {'temperature': 0.0}},
).run()

# Evaluate a local sampler
reports = Evaluator(
    sampler=sampler,
    datasets=['gsm8k'],
    template=template,
    sampler_kwargs={'adapter_uri': 'twinkle://my-adapter'},
    task_config={'limit': 100, 'generation_config': {'max_tokens': 2048}},
).run()
```

## Constructor arguments

| Parameter | Meaning |
|---|---|
| `datasets` | Non-empty list of EvalScope dataset names |
| `sampler` / `api` | Choose one. `sampler` is any object implementing `sample(inputs, sampling_params=..., **kwargs) -> sequences`; `api` must be a `twinkle_agentic.protocol.base.API` instance |
| `model_id` | Model name. When not passed, `sampler.model_id`, `api.model`, and `api.model_name` are tried in turn; an error is raised if none can be obtained |
| `template` | `Template` used by the sampler path; special-token decoding and `parse_tool_call` read its tokenizer; when not passed, `sampler.template` is used |
| `sampler_kwargs` | Extra keyword arguments for every `sampler.sample(...)`, such as `adapter_uri` |
| `sampler_batch_size` | Micro-batch size; by default taken from `task_config.eval_batch_size` (8) |
| `sampler_batch_wait_ms` | Milliseconds to wait while assembling a batch. Default 5.0 |
| `task_config` | Remaining fields passed through to EvalScope's `TaskConfig` |

`task_config` must not set the fields Twinkle takes over itself: `model`, `model_id`, `datasets`, `eval_type`, `eval_backend`, `model_task`, `api_url`, `api_key`, `model_args`. `template`, `sampler_kwargs`, and the two batch parameters are only meaningful for the sampler path; passing them together with `api` is an error. Configuration errors at construction raise `EvaluatorConfigError` (a `ValueError` subclass).

## run

`run()` sets `eval_type=EvalType.CUSTOM`, `eval_backend=EvalBackend.NATIVE`, and `model_task='text_generation'` and returns EvalScope's `dict[str, Report]` as is. An instance can run only once; repeated calls raise `RuntimeError`.

- `resolved_task_config`: the `TaskConfig` actually built.
- `output_dir`: the `work_dir` after EvalScope creates the output directory.

`run()` raises `ImportError` when EvalScope is not installed; install it with `pip install 'twinkle-kit[eval]'`.

## Behavior of the two paths

### API path

Each EvalScope request is converted into a `Trajectory` (the four roles `system` / `user` / `assistant` / `tool`, with `tool_calls` and `tool_call_id` kept as is) and then `api(trajectory, sampling_params, **overrides)` is called. An `OpenAI` instance additionally receives OpenAI fields such as `timeout`, `frequency_penalty`, `logit_bias`, `reasoning_effort`, and `extra_body`, plus `tool_choice`; `tool_choice='any'` maps to `'required'`, and a specified function name maps to `{'type': 'function', 'function': {'name': ...}}`.

`repetition_penalty` cannot be mapped exactly onto the OpenAI protocol: the same value must be passed in `extra_body`, otherwise `UnsupportedCapabilityError` is raised.

### Sampler path

- Continuous-batching samplers (vLLM, SGLang, where `sample` carries the `_enable_continous_work` marker): `sampler.sample([trajectory], ...)` is called once per trajectory, and the engine batches internally.
- Other samplers (such as transformers): requests are merged through `SamplerBatcher`. Requests with exactly the same sampling parameters and `sampler_kwargs` form one physical batch, with at most `sampler_batch_size` entries, waiting at most `sampler_batch_wait_ms`; when the batch size falls short of `data_parallel_width(sampler.device_mesh)`, the last input is repeated to fill it. If one physical batch fails, all requests in the batch receive `SamplerBatchError`.
- The response is taken from `sequences`; `stop_reason` of `abort` / `error` raises `BackendContractError`. For the assistant message, the structured result of `new_input_feature.messages[-1]` (including `tool_calls`) is preferred, otherwise the `decoded` text is used. When tools are present but the response has no structured `tool_calls`, `template.parse_tool_call(decoded)` is called to parse it; templates without that method raise `UnsupportedCapabilityError`.
- `top_logprobs` requires `logprobs=True`, and the sequences must carry `tokens` with aligned `logprobs`; `template.decode` is used to restore the tokens.

## Capability boundaries

Content parts support `text`, `reasoning`, `image`, `video`, and `audio`: the API path passes the three media types through to the OpenAI-compatible service (audio accepts WAV and MP3, and bare Base64 is automatically wrapped as a data URI); on the sampler path, `image`/`video` depend on whether `template.media_types` supports them, and `audio` is never supported. Video is accepted only as a whole; specifying `start`, `end`, or `fps` is an error; a single user message cannot mix `reasoning` with media.

The following raise `UnsupportedCapabilityError` before evaluation rather than silently approximating or ignoring: streaming; unsupported content part types; explicitly writing a generation field the adapter does not support (the sampler path supports only `max_tokens`, `seed`, `stop_seqs`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `n`, `logprobs`, `top_logprobs`); evaluation with tools requires `generation_config.n == 1`, and `tool_choice` on the sampler path accepts only `'auto'` / `'none'`.

`BackendContractError` (a `RuntimeError` subclass) means the sampler or API returned a value that violates the contract: empty choices, `tool_calls` that is not a sequence, arguments that are not a JSON object, etc.

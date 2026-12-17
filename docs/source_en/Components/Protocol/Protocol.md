# Protocol

The Protocol module provides an abstract LLM API client interface and its OpenAI-compatible implementation. It connects Twinkle's `Trajectory` / `SamplingParams` data types to external LLM inference services.

## API base class

```python
from abc import ABC, abstractmethod
from twinkle.data_format import Trajectory
from twinkle.data_format.message import Message
from twinkle.data_format.sampling import SamplingParams

class API(ABC):
    """Abstract LLM API client: Trajectory + SamplingParams -> assistant Message"""

    @abstractmethod
    def __call__(
        self,
        trajectory: Trajectory,
        sampling_params: SamplingParams,
        **kwargs,
    ) -> Union[Message, List[Message]]:
        raise NotImplementedError()
```

The `API` class defines a simple contract: given a conversation trajectory and sampling parameters, return one or more assistant messages.

## OpenAI

`OpenAI` is the built-in implementation, compatible with any endpoint that supports the `/v1/chat/completions` protocol (OpenAI, Azure OpenAI, vLLM, SGLang, Ollama, etc.).

```python
from twinkle_agentic.protocol.openai import OpenAI

api = OpenAI(
    model='qwen3.5-32b',
    base_url='http://localhost:8000/v1',
    api_key='EMPTY',
)
```

### Parameters

| Parameter | Type | Description |
|------|------|------|
| `model` | `str` | Model name passed in API requests. |
| `api_key` | `str` | API key. Defaults to the `OPENAI_API_KEY` environment variable. |
| `base_url` | `str` | Base URL of the API endpoint (e.g. `http://localhost:8000/v1`). |
| `concurrency` | `int` | Upper bound on in-flight requests at the same time; `None` means no limit. The limit applies per instance and is shared by all threads holding that instance; a module-level client caps the whole process. |
| `timeout` | `float` | Per-request timeout in seconds; `None` uses the SDK default. |
| `max_retries` | `int` | Number of SDK retries on transient errors (429, 5xx, timeouts, disconnects) with exponential backoff; `None` uses the SDK default. |
| `client_kwargs` | `Dict` | Other arguments accepted by the `openai.OpenAI` constructor. |

### Usage

```python
from twinkle.data_format import Trajectory
from twinkle.data_format.sampling import SamplingParams

trajectory = {
    'messages': [
        {'role': 'user', 'content': '法国的首都是什么？'},
    ]
}

sp = SamplingParams(temperature=0.7, max_tokens=512)
reply = api(trajectory, sp)
# reply is a Message dict: {'role': 'assistant', 'content': '...'}
```

### Features

- **Tool calling**: maps `trajectory['tools']` into the API request automatically and parses the structured `tool_calls` in the response.
- **Reasoning content**: keeps the `reasoning_content` returned by reasoning-capable models (such as o1-style reasoning).
- **Finish reason**: exposes `finish_reason` in the returned message, so multi-turn drivers can detect length truncation.
- **Multiple samples**: when `sampling_params.num_samples > 1`, returns a list of messages (one per choice).

### Where the concurrency limit lives

The number of in-flight requests is rate-limited inside the `OpenAI` object rather than decided by the caller's thread pool: the caller's thread count sets the local degree of parallelism and should be large; the provider quota belongs to the endpoint and should be small. The same object coordinates both, so a single module-level client can cap the whole process.

## APISampler

`APISampler` normalizes one conversation turn of an `API` into a `SampledSequence`, so the output of an external API can enter training like sampler output:

```python
from twinkle.template import Template
from twinkle_agentic.protocol.api_sampler import APISampler

sampler = APISampler(api, template, tools=None, appended_as='demonstration', api_kwargs=None)
sampled = sampler(prefix, sampling_params)
```

- appended_as: how this turn enters training. `'demonstration'` is counted in the SFT loss and skipped by RL; `'context'` is not counted in the loss. `'completion'` is rejected: the API does not return per-token log-probs, so it cannot claim to have them.
- api_kwargs: request fields forwarded to every API call.
- Arguments such as `adapter_path` / `use_base_model` passed at call time are accepted and ignored: there is no notion of a weight set on the API side.

## Custom API client

To integrate a non-OpenAI API, subclass `API`:

```python
from twinkle_agentic.protocol.base import API

class MyCustomAPI(API):

    def __call__(self, trajectory, sampling_params, **kwargs):
        # Call the custom endpoint
        response = my_llm_client.chat(
            messages=trajectory['messages'],
            temperature=sampling_params.temperature,
        )
        return {'role': 'assistant', 'content': response.text}
```

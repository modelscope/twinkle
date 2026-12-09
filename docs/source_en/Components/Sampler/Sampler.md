
# Sampler

`Sampler` generates completions for one or more trajectories and is the sampling component of rollout. The base class defines a unified interface, and the three backend implementations differ only in the engine and the way weights are synchronized:

| Class | Engine | Use case |
|---|---|---|
| `vLLMSampler` | vLLM AsyncLLM | The standard choice; PagedAttention and continuous batching, with LoRA mixed batching |
| `SGLangSampler` | SGLang Engine | Throughput comparable to vLLM with simpler weight sync; no LoRA incremental sync |
| `TransformersSampler` | `AutoModelForCausalLM.generate` | Environments without an inference engine dependency; can serve as the sampling view of a `TransformersModel` during training without copying weights |

In ms-swift, the backend is selected with `--rollout_sampler vllm|sglang`; `TransformersSampler` is for deployments and tests without vLLM / SGLang.

On the server, the backend is selected by `sampler_type` in the configuration: `vllm` / `vllm_async`, `sglang` / `sglang_async`, `torch` (constructs `TransformersSampler`), and `mock` for testing. {ref}`client-side streaming GRPO example <client-async-grpo>` uses `vllm`, and sampling and training are scheduled by the client's `StreamingDriver`.

## Base class interface

```python
from twinkle.sampler import Sampler

class Sampler:
    def sample(self, inputs, sampling_params=None, adapter_name='', *, num_samples=1) -> List[SampleResponse]: ...
    def encode(self, inputs, pooling_params=None, adapter_name='') -> List[PoolingResponse]: ...
    def set_template(self, template_cls, **kwargs): ...
    def apply_patch(self, patch_cls, **kwargs): ...
    def close(self): ...
```

- `inputs`: a `Trajectory` or a list of them. A trajectory with `messages` is encoded by `template`; a trajectory with `input_ids` is sent to the engine directly.
- `sampling_params`: a `SamplingParams` or a dict of the same shape; `num_samples` decides the number of generations per prompt. The returned `SampleResponse` objects correspond one to one with the inputs, and each contains `num_samples` `SampledSequence` objects (see [Sampling](../Data%20Format/Sampling.md)).
- `encode`: pooling forward that outputs embeddings, classification scores, or relevance scores. Only the vLLM and SGLang implementations override it; other backends raise `NotImplementedError`.
- `set_template(template, **kwargs)`: replaces the template on all replicas; `template` can be an instance, a class, or a registered name.
- `apply_patch(patch_cls, **kwargs)`: applies a patch to the engine; see [Patch](../Patch/Patch.md).
- `close()`: first calls the subclass's `shutdown` to close the engine, then releases the replicas it holds.

The three backends share the same constructor signature: `(model_id, engine_args=None, device_mesh=None, template=None, template_kwargs=None)`. `device_mesh` describes the data-parallel replica layout; `engine_args` is passed to the engine as is. When `tensor_parallel_size` is not given, it is set automatically from the number of visible devices; when the random seed is not given, it is `42 + rank` by rank so that the replicas sample differently.

## Common keyword arguments of sample

All three implementations accept the following on `sample`:

| Argument | Meaning |
|---|---|
| `adapter_name` / `adapter_path` | The LoRA name and path used uniformly for this call |
| `adapter_paths` | A per-input list of LoRA paths; `None` means the base model. Mutually exclusive with `adapter_path` |
| `use_base_model` | Ignore loaded LoRAs |
| `session_id` | Routing key: calls with the same `session_id` land on the same replica, so the prefix cache of a multi-turn episode stays in place |
| `token_only` (vLLM / SGLang) | Return tokens and logprobs only, with no template processing; the inputs must already carry `input_ids` |
| `return_encoded` (vLLM / Transformers) | Return the encoded `InputFeature` in the response |
| `strict` (Transformers) | When `False`, an input whose encoding or generation fails returns an empty result instead of raising |

`max_tokens=0` scores the prompt only and appends no assistant message.

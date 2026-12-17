
# TransformersSampler

`TransformersSampler` samples with `AutoModelForCausalLM.generate()` and does not depend on an inference engine. There are two modes:

- Load a model and sample (pass `model_id`).
- Act as the sampling view of an existing `TransformersModel` (pass `model`): generation is done by that model's workers, using the weights they already hold, without copying a second model or synchronizing weights. Constructing it this way on the driver during training (without passing `remote_group`, since it holds no weights itself) lets you sample directly from the current policy.

```python
from twinkle.sampler import TransformersSampler

sampler = TransformersSampler(model_id='Qwen/Qwen3.5-4B', template='Qwen3_5Template')
responses = sampler.sample([traj], sampling_params={'max_tokens': 256})

# During training: reuse the training model's workers
sampler = TransformersSampler(model=training_model, template=template)
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `model_id` | Model ID or local path; mutually exclusive with `model`. Passing neither or both raises an error |
| `model` | A `TransformersModel`; sampling is delegated to its workers |
| `engine_args` | Passed to `TransformersEngine`: `dtype`, `device_map`, `max_model_len`, `attn_implementation`, `trust_remote_code`, and other arguments accepted by `from_pretrained`. `max_batch_size` (default 8) is the number of prompts merged into each `generate()` call; larger is faster until the padding waste between long and short prompts and the activation GPU memory offset the gain. Ignored when `model` is passed |
| `device_mesh` | Data-parallel layout. Ignored when `model` is passed; the model handles the sharding itself |
| `template` / `template_kwargs` | The template used to encode `messages` inputs. In `model` mode it is handed to the model, and encoding happens on the model side |

## sample

```python
sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *,
       return_encoded=False, use_base_model=False, adapter_paths=None, strict=True, session_id=None)
```

- `inputs` can be an `InputFeature` with `input_ids` or a `Trajectory` with `messages` (which requires passing `template` at construction).
- `max_tokens == 0` behaves the same as the vLLM backend: one token is generated and discarded, only to obtain the prompt logprobs.
- `adapter_paths`: accepted for alignment with `vLLMSampler`, but peft can only activate one adapter at a time, so inputs are grouped by adapter and batched separately. Correct, but slower as the number of adapters grows. Mutually exclusive with `adapter_path`.
- `strict=False`: an input whose encoding or generation fails returns an empty `SampleResponse` (`stop_reason='error'`) instead of aborting the whole batch, and the result list still aligns with `inputs`.
- In `model` mode, when the batch is smaller than the model's DP width, the last input is repeated to fill the batch and then trimmed back, which avoids an empty shard hanging the collective communication.

## Other methods

- `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)`: yields `(delta_text, finish_reason)`.
- `sleep(level=1)` / `wake_up(tags=None)`: release and restore engine GPU memory. In `model` mode there is no engine of its own, so calling them raises `RuntimeError`; call the corresponding methods on the model instead.
- `add_adapter_to_sampler` raises `NotImplementedError`: this backend only loads adapters from disk, so pass `adapter_path` to `sample`.
- `get_state_keys()`: the state keys saved by the engine.

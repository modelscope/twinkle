
# vLLMSampler

`vLLMSampler` is based on vLLM's AsyncLLM engine and is the standard sampling backend.

```python
import twinkle
from twinkle import DeviceMesh
from twinkle.data_format import SamplingParams, Trajectory
from twinkle.sampler import vLLMSampler

twinkle.initialize(mode='local', nproc_per_node=1)

sampler = vLLMSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    engine_args={'enable_lora': True, 'max_lora_rank': 16},
    device_mesh=DeviceMesh.from_sizes(dp_size=1),
    template='Qwen3_5Template',            # an instance, a class, or a registered name; set_template can also be used later
)

responses = sampler.sample(
    [Trajectory(messages=[{'role': 'user', 'content': 'What is 2 + 3?'}])],
    sampling_params=SamplingParams(max_tokens=512, temperature=0.7, top_p=0.9, num_samples=4),
    adapter_path='path/to/lora',           # a saved LoRA whose rank does not exceed max_lora_rank
)
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `model_id` | HuggingFace / ModelScope model ID or local path |
| `engine_args` | Passed to `VLLMEngine`, that is, the arguments of vLLM's `AsyncLLM`. When `tensor_parallel_size` is not given, it is set from the number of visible devices; when `seed` is not given, it is `42 + rank` by rank |
| `device_mesh` | Data-parallel layout, one engine per replica |
| `template` / `template_kwargs` | The template used to encode `messages` inputs, built on each replica |

At construction time, `VLLM_WORKER_MULTIPROC_METHOD` is set to `spawn`, and the engine is created on a background event loop (vLLM's async methods must be called on the loop that created the engine). Once the engine is built, `collective_rpc('monkey_patch_model')` patches each worker, and the `VLLMLoraWeights` patch is applied. `shutdown` is registered with `atexit`.

## Methods

### sample

```python
sampler.sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *,
               return_encoded=False, use_base_model=False, adapter_paths=None,
               token_only=False, session_id=None) -> List[SampleResponse]
```

- When `inputs` carries `messages`, template encoding is needed; when it carries `input_ids`, it is sent to the engine directly. Encoded multimodal inputs keep `engine_input_ids` and the original media.
- `adapter_paths`: per-input LoRA paths. vLLM keeps up to `max_loras` adapters resident and can mix them in the same running batch, so a multi-tenant service does not have to serialize by adapter. The engine must be built with `enable_lora=True`. Mutually exclusive with `adapter_path`.
- `token_only`: return token IDs and logprobs only, with no template processing or training-feature assembly; the inputs must already carry `input_ids`.
- `session_id`: routing key; calls of the same multi-turn episode land on the same replica.

Returns a `SampleResponse` list of the same length as the inputs, each containing `num_samples` `SampledSequence` objects. `sampling_params.max_tokens=0` scores the prompt only.

### encode

`encode(inputs, pooling_params=None, adapter_name='', adapter_path=None, *, adapter_paths=None) -> List[PoolingResponse]`: pooling forward that outputs embeddings or classification scores through the head specified by `pooling_params`. Routing, encoding, and LoRA resolution are the same as in `sample`. The engine must be built with `engine_args={'runner': 'pooling'}`, otherwise vLLM has no pooling head to run.

### Streaming

- `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)`: a generator that yields `(delta_text, finish_reason)` step by step; internally it encodes with the template's `encode_prompt` and sends the media to the engine together with it.
- `sample_stream_to_queue(queue, inputs, ...)`: pushes the streaming deltas to a cross-process Ray queue.

### GPU memory and cache

- `sleep(level=1)`: releases engine GPU memory in colocate mode. `wake_up(tags=None)` restores the weights / KV cache, and the engine is ready when the call returns.
- `reset_prefix_cache()` / `reset_mm_cache()` / `reset_encoder_cache()`: clear the prefix cache, the multimodal cache, and the encoder cache.

### Weight sync

Weights are broadcast by the `CheckpointEngine` over NCCL / HCCL. `receive_weights(...)` streams the arriving tensors into the vLLM workers in buckets and does not accumulate a full copy of the weights on the GPU; LoRA increments are transferred over the ZMQ + CUDA IPC channel of the worker extension. See [CheckpointEngine](../Checkpoint%20Engine/CheckpointEngine.md).

### Others

- `get_spec_decode_metrics(reset=True)`: the speculative-decoding draft / accept counts of each replica since the last call.
- `unload_adapter_paths(adapter_paths)`: unloads loaded LoRAs. `load_full_weights_from_path(path)`: reads a whole-model HF checkpoint from disk and streams it into the engine's base model, without going through the training model; the checkpoint directory of full-parameter training has no `adapter_config.json` and likewise goes through this path to replace the base-model weights. When `path` is not passed, `model_id` is used. A return value of 0 means the path was already loaded, and 1 means it was reloaded.

## Remote execution

```python
import twinkle
from twinkle import DeviceGroup, DeviceMesh
from twinkle.sampler import vLLMSampler

twinkle.initialize('ray', groups=[DeviceGroup(name='sampler', ranks=4, device_type='cuda')])

sampler = vLLMSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    device_mesh=DeviceMesh.from_sizes(dp_size=4),
    remote_group='sampler',
)
```

`sample`, `sleep`, `wake_up`, and the like are dispatched under `@remote_class` / `@remote_function` across the declared number of replicas, and the caller only receives the return values. See [RemoteClass](../Training%20Middleware/RemoteClass.md).

## Environment variables

| Variable | Meaning |
|---|---|
| `TWINKLE_VLLM_IPC_TIMEOUT_S` | Timeout in seconds for the IPC channel (ZMQ REQ/REP) to the vLLM worker extension; default 300, must be greater than 0 |

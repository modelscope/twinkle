
# SGLangSampler

`SGLangSampler` is based on the SGLang engine, and its interface is aligned with `vLLMSampler`: tensor parallelism is taken from the number of visible devices, sampling is dispatched across data-parallel replicas, and weights arrive through the NCCL / HCCL broadcast of the `CheckpointEngine`.

```python
from twinkle.sampler import SGLangSampler

sampler = SGLangSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    engine_args={'enable_lora': True, 'enable_memory_saver': True},
    template='Qwen3_5Template',
)
responses = sampler.sample([traj], sampling_params=SamplingParams(max_tokens=512))
```

## Constructor arguments

Same as `vLLMSampler`: `model_id`, `engine_args`, `device_mesh`, `template`, `template_kwargs`.

- `engine_args` is passed to `SGLangEngine` as is. User-provided keys are first validated against the `ServerArgs` fields of the installed sglang; a misspelled or removed key raises `RuntimeError` directly instead of being silently filtered on the engine side. `tensor_parallel_size`, `data_parallel_size`, and `enable_memory_saver` are twinkle's own keys and are not validated.
- When `tensor_parallel_size` is not given, it is set from the number of visible devices; when `random_seed` is not given, it is `42 + rank` by rank.
- The engine is created on a background event loop: sglang binds the `tokenizer_manager` handle to the loop that created it, so calling it from another loop fails.

## Differences from vLLM

- Weight transfer is simpler: sglang's `update_weights_from_tensor` serializes to the TP workers itself, with no ZMQ + CUDA IPC layer, and `SGLangEngine` streams the received tensors into the engine in buckets.
- `sleep(level)` / `wake_up(tags)` require `engine_args={'enable_memory_saver': True}` and release by region rather than by level. When it is not enabled, only a warning is logged and nothing is done.
- **LoRA incremental sync is not supported**: sglang registers adapters from a path, not from tensors, so `sync_weights(merge_and_sync=False)` cannot push LoRA weights incrementally. Use the default `sync_weights(merge_and_sync=True)` to send the merged base-model weights.
- `encode` requires starting the engine with `engine_args={'is_embedding': True}`; this flag routes the model to sglang's pooling forward.

## Methods

| Method | Description |
|---|---|
| `sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *, adapter_paths=None, use_base_model=False, token_only=False, session_id=None)` | Same semantics as vLLM. For per-input LoRA, `adapter_paths` are carried by sglang per request (`lora_path`), and one running batch holds at most `max_loras_per_batch` adapters |
| `encode(...)` | Pooling forward |
| `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)` | Yields `(delta_text, finish_reason)` |
| `sleep(level=1)` / `wake_up(tags=None)` | Requires `enable_memory_saver=True` |
| `reset_prefix_cache()` | Clears the prefix cache |
| `receive_weights(...)` | Receives broadcast weights and streams them into the engine |
| `apply_patch(patch_cls, **kwargs)` | Applies a patch to the engine |

# Incremental Sync

`CheckpointEngineManager(sync_backend='delta_sharded')` transfers only the weight elements that changed, instead of pushing everything each time. In RL training, one optimizer step usually changes only a few parameters (with LoRA, only the adapter), so most of the bandwidth of a full sync is spent on bytes that did not change.

```python
from twinkle.checkpoint_engine import CheckpointEngineManager, DeltaSyncConfig

manager = CheckpointEngineManager(
    model=model, sampler=sampler,
    mode='standalone',                 # delta only supports standalone deployment
    sync_backend='delta_sharded',
    delta_config=DeltaSyncConfig(bucket_bytes=64 << 20),
)
manager.sync_weights()                 # Full transfer the first time; afterwards only the changes are transferred
```

## How It Works

- **First sync (seed)**: goes through the training backend's own full weight export (the shard reassembly of FSDP / Megatron and the TP/PP fusion are both reused), sends the complete weights to the sampling side, and at the same time builds a baseline snapshot of each shard.
- **Afterwards (steady)**: the training backend exports the difference from the baseline: for each parameter, the changed positions (int32 indices) and the changed values (BF16), bucketed by `bucket_bytes` into flushes and broadcast to the sampling side through a ZMQ manifest + NCCL/HCCL; the sampling side writes back sparsely by index.
- Transport is decoupled from the training backend: the gather uses the training engine's own process group to collect each rank's difference to rank 0, and the sending pipeline only does bucketing and broadcast. GPU uses `DeltaShardedCheckpointEngine` (NCCL), NPU uses the HCCL version; the SGLang sampler uses `transport='collect'`, where the manager hands the flush stream over to be applied in-process in the sampler.

## DeltaSyncConfig

| Argument | Meaning |
|---|---|
| `bucket_bytes` | Byte limit per flush, default 64 MiB |
| `timeout_seconds` | Timeout of the sync RPC, default 300 |
| `gather_batch_size` | Parameter batch size per gather, default 32 |
| `delta_pin_snapshots` | The baseline snapshots (copied to host memory after the seed) use pinned memory, default `True`; `False` uses pageable, which reads back the difference somewhat more slowly, but does not OOM because the `cudaHostAlloc` of a whole shard group competes with other pinned allocations on the node |
| `free_cache_engine` | The SGLang sampling side releases the KV cache during sync (`sleep(level=1)`) and wakes afterwards, default `True`; requires the engine `enable_memory_saver=True`, otherwise it must be set to `False` |
| `transport` | `'wire'` (default, ZMQ manifest + NCCL/HCCL broadcast) or `'collect'` (returns after the flush reaches rank 0, then applied in-process in the SGLang process) |

## Limitations

- Only `mode='standalone'` is supported; `warm()` (warming a new replica) is not available in delta mode, because the replica set of a delta session is fixed.
- `merge_and_sync` semantics are the same as in full sync: with `False`, the base model is synced the first time and only the LoRA adapters afterwards.

# NCCLCheckpointEngine

A checkpoint engine that transfers weights between GPUs with NCCL. It is the default choice for separate (`standalone`) deployment on CUDA. It is usually constructed automatically by `CheckpointEngineManager`; the manual flow below is for understanding the engine interface.

## Usage Example

```python
from twinkle.checkpoint_engine import NCCLCheckpointEngine

# Training process (rank 0, master)
engine = NCCLCheckpointEngine(bucket_size=512 << 20)
engine.is_master = True                 # Set before prepare()
metadata = engine.prepare()             # The master returns rendezvous metadata
engine.init_process_group(rank=0, world_size=5, master_metadata=metadata)
await engine.send_weights(model.named_parameters())
engine.finalize()

# Inference processes (rank 1-4)
engine = NCCLCheckpointEngine(bucket_size=512 << 20)
engine.prepare()
engine.init_process_group(rank=1, world_size=5, master_metadata=metadata)
async for name, tensor in engine.receive_weights():
    ...                                 # Streamed into the engine
engine.finalize()
```

`build_topology(trainer_world_size, rollout_world_size, metadata)` computes each worker's `rank` / `world_size` / `master_metadata` from the `prepare()` metadata of each worker; the manager uses it to distribute the arguments.

## Constructor Arguments

| Argument | Meaning |
|---|---|
| `bucket_size` | Weight bucket size in bytes, default `3072 << 20` (3 GiB). Larger buckets transfer more efficiently, but the staging buffer takes more GPU memory |
| `group_name` | Name of the standalone NCCL communicator, default `'twinkle_ckpt'`; unrelated to the default process group of `torch.distributed` |
| `rebuild_group` | `False` (default): `finalize` keeps the communicator and ZMQ channel for reuse in the next sync; `True`: destroyed and rebuilt every time |
| `rollout_dtype` | Target dtype of the weights before sending, default `torch.bfloat16` |

`is_master` is set by the manager before `prepare()`. `init_process_group` is idempotent: it returns directly when the group is already built and `rebuild_group=False`. `close()` forces a full cleanup as if `rebuild_group=True`.

## Features

- Weights are streamed by bucket, so a large model does not need to materialize all weights at once; only trainer rank 0 actually sends.
- The metadata handshake goes over ZMQ (with HMAC authentication); the weights go by NCCL broadcast, transferred directly between GPU memories.
- It cannot be used for same-card colocate topologies (NCCL rejects duplicate GPUs); use `IPCCheckpointEngine` instead.

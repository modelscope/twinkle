# CheckpointEngine

CheckpointEngine is a component for synchronizing model weights between the trainer and inference processes. It is mainly used for weight synchronization between the Actor model and the rollout sampler in RLHF training.

`CheckpointEngineManager` provides four modes:

- `auto`: local objects use `naive`; Ray actor handlers use `standalone`.
- `naive`: the model's weight generator is streamed directly into the local sampler, with no CheckpointEngine created.
- `colocate`: Ray actors that share physical devices synchronize through device IPC; when the NPU does not support device IPC, a shared-memory bucket is used.
- `standalone`: separately deployed Ray actors use NCCL on GPU and HCCL on NPU.

`auto` does not infer `colocate`, because the driver cannot reliably determine the actual device placement of an actor.

When vLLM is used on CUDA or Ascend NPU, same-card synchronization pairs each vLLM TP worker with a training worker by physical device UUID, and the two transfer weights directly; the sampler actor only handles the control calls. The ordering of the visible device list of an NPU actor does not change this pairing. Setting `TWINKLE_DISABLE_DIRECT_VLLM_SYNC=1` makes `sync_weights()` use the checkpoint engine path; this switch does not affect `warm()` for new replicas. Other sampler backends also use the checkpoint engine path.

## CheckpointEngineManager

Day-to-day use only needs the manager, which selects the transfer path by deployment form and manages the synchronization lifecycle:

```python
from twinkle.checkpoint_engine import CheckpointEngineManager

manager = CheckpointEngineManager(model=model, sampler=sampler)
manager.sync_weights()          # Call after each training step; blocks until all replicas are written
```

| Constructor Argument | Meaning |
|---|---|
| `model` / `sampler` | The weight sender (the training model) and the receiver (the sampler; the reference model for `sync_ema`) |
| `mode` | `auto` / `naive` / `colocate` / `standalone`, see above |
| `platform` | Device platform, which decides which transport engine is chosen; when not given, it is inferred from the capabilities of both ends |
| `sync_backend` | `'full'` (default) transfers everything each time; `'delta_sharded'` transfers only the changes; see [Incremental Sync](Incremental-Sync.md) |
| `delta_config` | `DeltaSyncConfig`, the configuration for delta mode |
| `channel` | Transport channel name; multiple managers that share the same set of actors use it for isolation |
| `sleep_level` | colocate only: the sleep level at which the sampler weights are woken for synchronization; 0 means never sleep |
| `offload_kwargs` | colocate only: arguments for `model.offload_to_cpu` after synchronization |
| `rpc_timeout` | RPC timeout in seconds for each sync entry point (`sync_weights` / `warm` / `sync_ema` / `close`); when the peer is stuck in a collective, the error is raised here instead of blocking the driver forever; `None` uses the backend default |

Methods:

- `sync_weights(merge_and_sync=True)`: pushes the current weights to all sampler replicas; after completion, the policy version is incremented. `merge_and_sync=True` merges the LoRA into the base model and syncs every time; `False` syncs the base model the first time and afterwards only syncs the LoRA adapters incrementally. In standalone mode, `pause_generation` suspends new generation during synchronization; in-flight requests keep running, and generation resumes afterwards.
- `version()`: reads the current policy version without waiting for an ongoing synchronization.
- `warm(sub)`: warms a new sampler replica with the current weights (the warmup call of `add_workers`); only `standalone` + `full` is supported.
- `sync_ema(alpha)`: updates the reference model to the EMA of the policy weights (`ref = alpha·ref + (1-alpha)·policy`); requires the same `parallel_spec` on both sides, transferred pairwise per rank.
- `close()`: releases persistent communication state.
- `state_dict()` / `load_state_dict(state)`: saves / restores the policy version; new transfers still do a first full sync.

In colocate mode, synchronization also handles the handover of the device between the two roles: wake the sampler weights → write → offload the training model to CPU → wake the sampler KV cache; on return the sampler can generate. The training loop does the other half after it gets a batch (`sampler.sleep(level)` and `model.reload_to_gpu()`).

## Engine Interface

`CheckpointEngine` is the abstract base class for cross-process transport; `naive` mode does not go through it. Typical flow (trainer rank 0 sends, each rollout rank receives):

```python
class CheckpointEngine(ABC):
    is_master: bool                     # Set by the manager before prepare()

    def prepare(self) -> dict: ...      # Allocate transfer buffers and build the ZMQ channel; returns topology metadata
    @classmethod
    def build_topology(cls, trainer_world_size, rollout_world_size, metadata): ...
        # Derive each worker's rank / world_size / master_metadata from the prepare() metadata of all workers
    def init_process_group(self, rank, world_size, master_metadata): ...
    async def send_weights(self, weights): ...        # Trainer side; streams (name, tensor) by bucket
    async def receive_weights(self): ...              # Rollout side; asynchronously yields (name, tensor)
    def finalize(self): ...             # Release buffers; destroy the process group and channel when rebuild_group=True
    def close(self): ...                # Full release when no longer reused (forced cleanup as with rebuild_group=True)
```

Only trainer rank 0 actually sends in `send_weights`; the other trainer ranks consume the generator without sending. `TensorMeta` (`name` / `shape` / `dtype` / `offset`) describes the position of each tensor in the bucket.

## Available Checkpoint Engines

Twinkle provides four cross-process checkpoint engine implementations; `naive` mode bypasses these engines.

### NCCLCheckpointEngine

A checkpoint engine that uses NCCL for high-speed weight transfer between GPUs.

- High-speed transfer: point-to-point high-speed transfer between GPUs with NCCL
- Zero copy: transfers directly between GPU memories, without going through the CPU
- Bucketed transfer: supports bucketed transfer for large models

See [NCCLCheckpointEngine](NCCLCheckpointEngine.md)

### HCCLCheckpointEngine

A checkpoint engine that uses HCCL for weight transfer between Ascend NPUs.

- NPU optimization: weight transfer optimized for Ascend NPU
- Efficient communication: high-speed communication between NPUs with HCCL
- Compatible interface: the same interface as NCCLCheckpointEngine

See [HCCLCheckpointEngine](HCCLCheckpointEngine.md)

### IPCCheckpointEngine

A CUDA IPC engine for the case where the model and sampler Ray actors are placed on the same set of physical GPUs. NCCL refuses to bind multiple ranks to the same GPU, so this topology must map weight buckets between processes through CUDA IPC rather than broadcast across devices.

### XCCLCheckpointEngine

A checkpoint engine that uses BKCL (XCCL) for weight transfer on Kunlunxin XPU.

- XPU support: takes the role of NCCLCheckpointEngine on the cuda-alike XPU path
- relay fallback: handles duplicate local device index through the stateless `ProcessGroupXCCL` of `twinkle.comm` plus a socket relay
- Independent implementation: inherits directly from `CheckpointEngine` (not from the NCCL engine); bucketing and the metadata handshake follow the same set of interfaces

See [XCCLCheckpointEngine](XCCLCheckpointEngine.md)

## How to Choose

- **NCCLCheckpointEngine**: for GPU environments; provides the highest transfer performance
- **HCCLCheckpointEngine**: for Ascend NPU environments
- **XCCLCheckpointEngine**: for Kunlunxin XPU environments (selected automatically)
- **IPCCheckpointEngine**: for colocated Ray actors sharing physical GPUs
- **No engine (`naive`)**: for a local model and sampler in the same process

> With `merge_and_sync=False` (the base model is synced the first time and only the LoRA adapters afterwards) or when sampling by adapter name, the vLLM launch argument must have `enable_lora=True`; set it to `False` for `merge_and_sync=True` or full-parameter training.

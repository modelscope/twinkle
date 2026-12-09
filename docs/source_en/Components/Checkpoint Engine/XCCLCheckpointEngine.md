# XCCLCheckpointEngine

A checkpoint engine for Kunlunxin XPU. It transfers weights through BKCL (mounted into PyTorch as the `nccl`/XCCL backend).

## Usage Example

```python
from twinkle.checkpoint_engine import XCCLCheckpointEngine

engine = XCCLCheckpointEngine(bucket_size=512<<20)
# Used the same way as NCCLCheckpointEngine
```

On XPU this engine is selected automatically by `CheckpointEngineManager` / `CheckpointEngineMixin`; usually you do not need to construct it manually.

## Features

- **Independent implementation**: inherits directly from `CheckpointEngine`, not from the NCCL engine (so that XPU's needs do not become branches in the GPU path); bucketing and the ZMQ metadata handshake follow the same set of interface conventions.
- **XCCL group + relay fallback**: the communication group is provided by the `'xccl'` communicator of `twinkle.comm` (`comm/backends/xccl.py`). Constructing `ProcessGroupNCCL` directly deadlocks when two ranks share the same local device index, so it uses a stateless `ProcessGroupXCCL` on a separate rendezvous store instead, and provides a relay path for conflicting ranks.
- **Store-based initialization barrier**: the ready barrier goes through the rendezvous store, not a device collective.

## Why a Separate Engine Is Needed

BKCL identifies a rank's device by **local device index** and does not translate `CUDA_VISIBLE_DEVICES` to physical cards. When trainer and sampler are deployed separately on a single machine, the visible device on both sides is local `0`, which produces a duplicate `(host, index)` pair. In this case constructing `ProcessGroupNCCL` directly cannot form a ring, and the first broadcast deadlocks (600s WorkXCCL timeout).

`XCCLCheckpointEngine` exchanges `(hostname, local_device_index)` through the store, excludes the conflicting ranks from the XCCL group, and relays through a direct TCP socket by the XCCL member with the smallest rank. When there is no conflict, a flat stateless `ProcessGroupXCCL` is used.

## Use Cases

- Weight synchronization on Kunlunxin XPU (training ↔ sampling)
- Full weight synchronization under colocate / disaggregated RL (GRPO) (`merge_and_sync=True`)

## Limitations

- Multi-machine (inter-node/intra-node) broadcast is implemented but not yet verified; only the single-machine relay mode is currently verified.

> On Kunlunxin XPU, use `merge_and_sync=True` for weight synchronization; LoRA sampling is currently blocked by the vendor operator dtype (see the [XPU Support](../../Usage%20Guide/XPU-Support.md) guide).

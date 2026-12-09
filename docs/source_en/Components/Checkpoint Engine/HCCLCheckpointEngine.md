# HCCLCheckpointEngine

A checkpoint engine that uses HCCL for weight transfer between Ascend NPUs.

## Usage Example

```python
from twinkle.checkpoint_engine import HCCLCheckpointEngine

engine = HCCLCheckpointEngine(bucket_size=512<<20)
# Used the same way as NCCLCheckpointEngine
```

## Features

- **NPU optimization**: weight transfer optimized for Ascend NPU
- **Efficient communication**: high-speed communication between NPUs with HCCL
- **Compatible interface**: the same interface as NCCLCheckpointEngine

## Use Cases

HCCLCheckpointEngine is dedicated to Ascend NPU environments:

- Training on Huawei Ascend NPUs
- Synchronizing model weights between NPUs
- Large-scale NPU cluster deployment

## Constructor Arguments

Same as `NCCLCheckpointEngine`: `bucket_size` (default 3 GiB), `group_name`, `rebuild_group` (default `True`; destroyed and rebuilt after each sync), `rollout_dtype` (default bf16).

## Environment Variables

- `TWINKLE_CKPT_HCCL_META_TIMEOUT_S`:
  Controls the timeout (in seconds) of the HCCL CheckpointEngine metadata handshake channel (ZMQ REQ/REP).
  The default is `300`. The value should be an integer greater than `0`.

> In Ascend NPU environments, HCCLCheckpointEngine delivers performance comparable to NCCL.

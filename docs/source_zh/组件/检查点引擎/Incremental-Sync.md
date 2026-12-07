# 增量同步

`CheckpointEngineManager(sync_backend='delta_sharded')` 只传发生变化的权重元素，而不是每次全量推送。RL 训练里一个 optimizer step 通常只改动少量参数（LoRA 更是只动适配器），全量同步的带宽大部分花在没变的字节上。

```python
from twinkle.checkpoint_engine import CheckpointEngineManager, DeltaSyncConfig

manager = CheckpointEngineManager(
    model=model, sampler=sampler,
    mode='standalone',                 # delta 只支持分离部署
    sync_backend='delta_sharded',
    delta_config=DeltaSyncConfig(bucket_bytes=64 << 20),
)
manager.sync_weights()                 # 首次全量，之后只传变化
```

## 工作方式

- **首次同步（seed）**：走训练后端自己的全量权重导出（FSDP / Megatron 的分片重组、TP/PP 融合都复用），把完整权重发给采样端，同时建立每个分片的基线快照。
- **之后（steady）**：训练后端导出与基线的差——每个参数的变化位置（int32 索引）与变化值（BF16），按 `bucket_bytes` 分桶成 flush，经 ZMQ manifest + NCCL/HCCL 广播到采样端；采样端按索引稀疏写回。
- 传输与训练后端解耦：gather 用训练引擎自己的进程组把各 rank 的差收到 rank 0，发送管线只做分桶与广播。GPU 用 `DeltaShardedCheckpointEngine`（NCCL），NPU 用 HCCL 版本；SGLang 采样器走 `transport='collect'`，flush 流由 manager 直接交给采样器进程内应用。

## DeltaSyncConfig

| 参数 | 含义 |
|---|---|
| `bucket_bytes` | 每个 flush 的字节上限，默认 64 MiB |
| `timeout_seconds` | 同步 RPC 的超时，默认 300 |
| `gather_batch_size` | 每次 gather 的参数批大小，默认 32 |
| `delta_pin_snapshots` | 基线快照（seed 后拷到 host 内存）用 pinned 内存，默认 `True`；`False` 用 pageable，差值读回稍慢，但不会因整组分片 `cudaHostAlloc` 与节点上其他 pinned 分配竞争而 OOM |
| `free_cache_engine` | SGLang 采样端在同步期间释放 KV cache（`sleep(level=1)`）、结束后唤醒，默认 `True`；要求引擎 `enable_memory_saver=True`，否则须置 `False` |
| `transport` | `'wire'`（默认，ZMQ manifest + NCCL/HCCL 广播）或 `'collect'`（flush 收到 rank 0 后返回，交给 SGLang 进程内应用） |

## 限制

- 只支持 `mode='standalone'`；`warm()`（给新副本预热）在 delta 模式下不可用——delta 会话的副本集是固定的。
- `merge_and_sync` 语义与全量相同：`False` 时首次同步基模、之后只同步 LoRA 适配器。

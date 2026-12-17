# NCCLCheckpointEngine

使用 NCCL 在 GPU 间传输权重的检查点引擎，是 CUDA 上分离部署（`standalone`）的默认选择。通常由 `CheckpointEngineManager` 自动构造，下面的手动流程用于理解引擎接口。

## 使用示例

```python
from twinkle.checkpoint_engine import NCCLCheckpointEngine

# 训练进程（rank 0，master）
engine = NCCLCheckpointEngine(bucket_size=512 << 20)
engine.is_master = True                 # prepare() 之前设置
metadata = engine.prepare()             # master 返回 rendezvous 元数据
engine.init_process_group(rank=0, world_size=5, master_metadata=metadata)
await engine.send_weights(model.named_parameters())
engine.finalize()

# 推理进程（rank 1-4）
engine = NCCLCheckpointEngine(bucket_size=512 << 20)
engine.prepare()
engine.init_process_group(rank=1, world_size=5, master_metadata=metadata)
async for name, tensor in engine.receive_weights():
    ...                                 # 流式加载进引擎
engine.finalize()
```

`build_topology(trainer_world_size, rollout_world_size, metadata)` 由各 worker 的 `prepare()` 元数据算出每个 worker 的 `rank` / `world_size` / `master_metadata`，manager 用它分发参数。

## 构造参数

| 参数 | 含义 |
|---|---|
| `bucket_size` | 权重桶字节数，默认 `3072 << 20`（3 GiB）。桶越大传输效率越高，但 staging 缓冲占显存越多 |
| `group_name` | 独立 NCCL 通信器的名字，默认 `'twinkle_ckpt'`，与 `torch.distributed` 默认进程组无关 |
| `rebuild_group` | `False`（默认）`finalize` 保留通信器与 ZMQ 通道供下次同步复用；`True` 每次销毁重建 |
| `rollout_dtype` | 发送前权重的目标 dtype，默认 `torch.bfloat16` |

`is_master` 由 manager 在 `prepare()` 前设置。`init_process_group` 幂等：组已建好且 `rebuild_group=False` 时直接返回。`close()` 强制按 `rebuild_group=True` 彻底清理。

## 特性

- 权重按桶流式传输，大模型不需要一次性物化全部权重；只有 trainer rank 0 真正发送。
- 元数据握手走 ZMQ（带 HMAC 鉴权），权重走 NCCL 广播，GPU 显存间直传。
- 同卡 colocate 拓扑不能用它（NCCL 拒绝重复 GPU），改用 `IPCCheckpointEngine`。

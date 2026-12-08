# CheckpointEngine

CheckpointEngine (检查点引擎) 是用于在训练器和推理进程之间同步模型权重的组件,主要用于 RLHF 训练中 Actor 模型和 Rollout 采样器之间的权重同步。

`CheckpointEngineManager` 提供四种模式：

- `auto`：本地对象使用 `naive`；Ray actor handler 使用 `standalone`。
- `naive`：模型的权重生成器直接流式传入本地 sampler，不创建 CheckpointEngine。
- `colocate`：共享物理设备的 Ray actors 通过设备 IPC 同步；NPU 不支持设备 IPC 时使用共享内存桶。
- `standalone`：分离部署的 Ray actors 在 GPU 上使用 NCCL，在 NPU 上使用 HCCL。

`auto` 不会推断 `colocate`，因为 driver 无法可靠判断 actor 的实际设备放置。

在 CUDA 或昇腾 NPU 上使用 vLLM 时，同卡同步按物理设备 UUID 将每个 vLLM TP worker 与训练 worker 配对，两者直接传输权重，sampler actor 只负责控制调用。NPU actor 的可见设备列表排序不会改变这种配对。设置 `TWINKLE_DISABLE_DIRECT_VLLM_SYNC=1` 可使 `sync_weights()` 使用检查点引擎路径；该开关不影响新增副本的 `warm()`。其他 sampler 后端也使用检查点引擎路径。

## CheckpointEngineManager

日常使用只需要 manager，它按部署形态选传输路径并管理同步生命周期：

```python
from twinkle.checkpoint_engine import CheckpointEngineManager

manager = CheckpointEngineManager(model=model, sampler=sampler)
manager.sync_weights()          # 每个训练 step 后调用，阻塞到全部副本写完
```

| 构造参数 | 含义 |
|---|---|
| `model` / `sampler` | 权重发送方（训练模型）与接收方（采样器；`sync_ema` 时是参考模型） |
| `mode` | `auto` / `naive` / `colocate` / `standalone`，见上 |
| `platform` | 设备平台，决定选哪个传输引擎；不传时按两端能力推断 |
| `sync_backend` | `'full'`（默认）每次全量；`'delta_sharded'` 只传变化，见[增量同步](Incremental-Sync.md) |
| `delta_config` | `DeltaSyncConfig`，delta 模式的配置 |
| `channel` | 传输通道名，共享同一组 actor 的多个 manager 用它隔离 |
| `sleep_level` | 仅 colocate：同步时唤醒采样器权重的 sleep 级别，0 表示从不 sleep |
| `offload_kwargs` | 仅 colocate：同步后 `model.offload_to_cpu` 的参数 |
| `rpc_timeout` | 每个同步入口（`sync_weights` / `warm` / `sync_ema` / `close`）的 RPC 超时秒数，对端卡在集合通信里时在这里报错而不是永远阻塞 driver；`None` 用后端默认 |

方法：

- `sync_weights(merge_and_sync=True)`：把当前权重推到采样器的全部副本，完成后策略版本加一。`merge_and_sync=True` 每次把 LoRA 合并进基模再同步；`False` 首次同步基模、之后只增量同步 LoRA 适配器。standalone 同步期间 `pause_generation` 挂起新生成，在途请求继续跑，结束后恢复。
- `version()`：读当前策略版本，不等正在进行的同步。
- `warm(sub)`：给新增的采样副本预热当前权重（`add_workers` 的 warmup 调用），只支持 `standalone` + `full`。
- `sync_ema(alpha)`：把参考模型更新为策略权重的 EMA（`ref = alpha·ref + (1-alpha)·policy`），要求两侧 `parallel_spec` 相同，逐 rank 两两成组传输。
- `close()`：释放持久通信状态。
- `state_dict()` / `load_state_dict(state)`：保存 / 恢复策略版本；新传输仍会做首次全量同步。

colocate 模式下同步还负责设备在两个角色间的交接：唤醒采样器权重 → 写入 → 训练模型 offload 到 CPU → 唤醒采样器 KV cache，返回时采样器即可生成；训练循环拿到 batch 后做另一半（`sampler.sleep(level)` 与 `model.reload_to_gpu()`）。

## 引擎接口

`CheckpointEngine` 是跨进程传输的抽象基类，`naive` 模式不经过它。典型流程（trainer rank 0 发送，rollout 各 rank 接收）：

```python
class CheckpointEngine(ABC):
    is_master: bool                     # prepare() 之前由 manager 设置

    def prepare(self) -> dict: ...      # 分配传输缓冲、建 ZMQ 通道，返回拓扑元数据
    @classmethod
    def build_topology(cls, trainer_world_size, rollout_world_size, metadata): ...
        # 由各 worker 的 prepare() 元数据算出每个 worker 的 rank / world_size / master_metadata
    def init_process_group(self, rank, world_size, master_metadata): ...
    async def send_weights(self, weights): ...        # trainer 侧，按桶流式发送 (name, tensor)
    async def receive_weights(self): ...              # rollout 侧，异步产出 (name, tensor)
    def finalize(self): ...             # 释放缓冲；rebuild_group=True 时销毁进程组与通道
    def close(self): ...                # 不再复用时彻底释放（强制按 rebuild_group=True 清理）
```

`send_weights` 只有 trainer rank 0 真正发送，其他 trainer rank 消费生成器但不发。`TensorMeta`（`name` / `shape` / `dtype` / `offset`）描述桶内每个张量的位置。

## 可用的检查点引擎

Twinkle 提供四种跨进程检查点引擎实现；`naive` 模式会绕过这些引擎。

### NCCLCheckpointEngine

使用 NCCL 进行 GPU 间高速权重传输的检查点引擎。

- 高速传输: 使用 NCCL 实现 GPU 间点对点高速传输
- 零拷贝: 直接在 GPU 内存间传输,无需经过 CPU
- 分桶传输: 支持大模型的分桶传输

详见: [NCCLCheckpointEngine](NCCLCheckpointEngine.md)

### HCCLCheckpointEngine

使用 HCCL 进行昇腾 NPU 间权重传输的检查点引擎。

- NPU 优化: 专为昇腾 NPU 优化的权重传输
- 高效通信: 使用 HCCL 实现 NPU 间高速通信
- 兼容接口: 与 NCCLCheckpointEngine 保持一致的接口

详见: [HCCLCheckpointEngine](HCCLCheckpointEngine.md)

### IPCCheckpointEngine

适用于模型和 sampler Ray actors 被放置在同一组物理 GPU 上的 CUDA IPC 引擎。NCCL 会拒绝多个
rank 绑定同一张 GPU，因此该拓扑必须通过 CUDA IPC 在进程间映射权重 bucket，而不是跨设备广播。

### XCCLCheckpointEngine

使用 BKCL（XCCL）在昆仑芯 XPU 上进行权重传输的检查点引擎。

- XPU 支持: 在 cuda-alike XPU 路线上承担 NCCLCheckpointEngine 的角色
- relay 兜底: 经 `twinkle.comm` 的 stateless `ProcessGroupXCCL` 加 socket 中继处理重复的 local device index
- 独立实现: 直接继承 `CheckpointEngine`（不继承 NCCL 引擎），分桶与元数据握手沿用同一套接口

详见: [XCCLCheckpointEngine](XCCLCheckpointEngine.md)

## 如何选择

- **NCCLCheckpointEngine**: 适用于 GPU 环境,提供最高的传输性能
- **HCCLCheckpointEngine**: 适用于昇腾 NPU 环境
- **XCCLCheckpointEngine**: 适用于昆仑芯 XPU 环境（自动选择）
- **IPCCheckpointEngine**: 适用于共享物理 GPU 的 colocated Ray actors
- **不创建引擎 (`naive`)**: 适用于同一进程内的本地 model 和 sampler

> `merge_and_sync=False`（首次同步基模、之后只同步 LoRA 适配器）或按适配器名采样时，vLLM 启动参数须 `enable_lora=True`；`merge_and_sync=True` 或全参训练时设为 `False`。

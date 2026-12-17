
# DataLoader

`DataLoader` 按 `DeviceMesh` 取出当前数据并行 rank 应得的那一份批次，对读不出来的样本换补一个替代样本，并把读取位置记成可恢复的状态。它内部包一个 torch `DataLoader`，由 `@remote_class(execute='first')` 部署，Ray 模式下只有一个 worker 负责读数据。

```python
from twinkle.dataloader import DataLoader

dataloader = DataLoader(dataset, batch_size=32)
for batch in dataloader:
    ...

# Ray 模式：数据集在 dataloader 的 worker 里构建，避免跨进程 pickle
dataloader = DataLoader(create_dataset, batch_size=32, device_mesh=mesh, remote_group='actor')
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `dataset` | `Dataset` 实例，或返回 `Dataset` 的 callable。Ray 模式下推荐 callable：构建代码写在 driver，实际构建在 worker 内执行 |
| `batch_size` | 必填。全局批大小，须是 `device_mesh.data_world_size` 的整数倍 |
| `min_batch_size` | 一个批至少多少样本，小于它的尾部批丢弃；不传取 `data_world_size`，一个被 sampler 切分的批不能比它要喂的数据并行域窄 |
| `device_mesh` | 数据并行布局。torchrun 下整体同构，由 `twinkle.initialize` 自动注入，不必手传 |
| `data_seed` | 决定读取顺序，同一 seed 可复现，恢复后的 epoch 重放同一顺序 |
| `group_by_length` | 按长度相近分批以减少 padding，须同时给 `lengths` |
| `lengths` | 每个样本一个长度 |
| `data_sharding` | Megatron 的按 rank 分桶方案：每个 rank 拥有连续的一段数据，只在段内打乱，不生成全局顺序。需要 `dataset_length` 与 `batch_size`，忽略原 sampler 的顺序 |
| `retry_seed` | 替代样本的抽样种子，使失败的索引在每个 rank、每次运行都换到同一个替代样本；不传取进程级 torch 种子 |
| `max_retries` | 读不出来的样本最多换几次替代，默认 20；`0` 不替换，让原始错误抛出 |
| `**kwargs` | 其余传给 torch `DataLoader`（`num_workers`、`shuffle`、`drop_last`、`sampler` 等） |

`shuffle` 不直接交给 torch：torch 用全局 RNG 播种的 `RandomSampler` 既不可复现也无法在恢复时重放，这里翻译成由 `data_seed` 与 epoch 决定的 `EpochSampler`。自带 `sampler` 或 `batch_sampler` 的调用方保留自己的顺序。

## 工作方式

1. 迭代前按 `device_mesh` 构造 `ShardedBatchSampler`：基础 sampler 决定全局顺序并切成全局批，每个 rank 只取每个全局批中自己的一份，因此所有 rank 从同一 seed 得到同一排列。可迭代数据集改用 `StreamShardDataset`，同样按 rank 分片，并记录每个样本所属的源组以支持恢复。
2. 数据集经 `MapRetryDataset` 包装：样本读不出来或为空时按 `retry_seed` 抽一个替代索引，最多 `max_retries` 次，仍失败则跳过。包装发生在 worker 内读取数据的地方，不在主进程钩子里。
3. torch `DataLoader` 做合并：`collate_fn` 默认是恒等函数，样本合并交给模型；`set_processor(processor_cls, **kwargs)` 设置一个 `InputProcessor` 作为 `collate_fn`。带 processor 时按 `InputProcessor` 的任务类型做归约，见 [InputProcessor](../任务处理器/InputProcessor.md)。
4. 迭代时记录交给训练循环的样本数，供 checkpoint 保存。

`worker_init_fn` 由 `data_seed`、数据 rank 与 worker id 派生，每个 worker 的 RNG 不同且可复现。

## 方法

| 方法 | 说明 |
|---|---|
| `__iter__()` | 返回本 rank 的批次迭代器 |
| `__len__()` | 批次数 |
| `set_epoch(epoch)` | 每个 epoch 迭代前调用一次。不调用则每个 epoch 顺序相同，顺序由 seed 推出；dataloader 自己不数 epoch |
| `set_processor(processor_cls, **kwargs)` | 设置 `collate_fn`，`processor_cls` 可以是类名、插件 id、类、实例或 callable |
| `get_state()` | `{'version': 2, 'epoch', 'offset', 'consumed_train_samples', 'data_seed', ...}`，JSON 可序列化，放进 checkpoint |
| `load_state(state)` | 恢复到下一次迭代应继续的位置，支持版本 1（只有累计样本数）与 2 |
| `skip_consumed_samples(n)` | 旧 checkpoint 只存了累计样本数时的恢复入口，按 `n` 反推 epoch 与偏移 |
| `resume_from_checkpoint(consumed_train_samples, **kwargs)` | `skip_consumed_samples` 的别名 |

迭代返回的 `batch` 在 Ray 下是一个引用句柄，到使用它的 worker 才真正传输并解包，不占 driver 内存。

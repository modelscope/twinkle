# DataLoader

`DataLoader` takes, according to the `DeviceMesh`, the share of each batch that the current data-parallel rank should get, swaps in a replacement sample for any sample that cannot be read, and records the read position as resumable state. It wraps a torch `DataLoader` internally and is deployed with `@remote_class(execute='first')`. In Ray mode only one worker reads data.

```python
from twinkle.dataloader import DataLoader

dataloader = DataLoader(dataset, batch_size=32)
for batch in dataloader:
    ...

# Ray mode: the dataset is built inside the dataloader worker to avoid cross-process pickle
dataloader = DataLoader(create_dataset, batch_size=32, device_mesh=mesh, remote_group='actor')
```

## Constructor Arguments

| Argument | Meaning |
|---|---|
| `dataset` | A `Dataset` instance, or a callable that returns a `Dataset`. In Ray mode a callable is recommended: the construction code is written in the driver and the actual construction runs inside the worker |
| `batch_size` | Required. Global batch size; must be an integer multiple of `device_mesh.data_world_size` |
| `min_batch_size` | Minimum number of samples in a batch; tail batches smaller than this are dropped. If not given, defaults to `data_world_size`. A batch cut by the sampler cannot be narrower than the data-parallel domain it feeds |
| `device_mesh` | Data-parallel layout. Under torchrun the whole mesh is homogeneous, and it is injected automatically by `twinkle.initialize`, so you do not need to pass it |
| `data_seed` | Determines the read order. The same seed is reproducible, and after a resume the epoch replays the same order |
| `group_by_length` | Groups samples of similar length into batches to reduce padding; `lengths` must be given as well |
| `lengths` | One length per sample |
| `data_sharding` | Megatron's per-rank bucketing scheme: each rank owns a contiguous segment of the data, shuffles only within that segment, and produces no global order. Requires `dataset_length` and `batch_size`; ignores the order of the original sampler |
| `retry_seed` | Sampling seed for replacement samples, so that a failed index maps to the same replacement sample on every rank and every run. If not given, the process-level torch seed is used |
| `max_retries` | Maximum number of replacement attempts for a sample that cannot be read; default 20. `0` disables replacement and lets the original error raise |
| `**kwargs` | The rest are passed to the torch `DataLoader` (`num_workers`, `shuffle`, `drop_last`, `sampler`, etc.) |

`shuffle` is not handed to torch directly: torch's `RandomSampler`, seeded from the global RNG, is neither reproducible nor replayable on resume, so here it is replaced with an `EpochSampler` determined by `data_seed` and the epoch. Callers that bring their own `sampler` or `batch_sampler` keep their own order.

## How It Works

1. Before iteration, a `ShardedBatchSampler` is built from the `device_mesh`: the base sampler decides the global order and cuts it into global batches, and each rank takes only its own share of each global batch, so all ranks get the same permutation from the same seed. Iterable datasets use `StreamShardDataset` instead, which is likewise sharded by rank and records the source group each sample belongs to, to support resume.
2. The dataset is wrapped in `MapRetryDataset`: when a sample cannot be read or is empty, a replacement index is sampled according to `retry_seed`, up to `max_retries` times; if it still fails, the sample is skipped. The wrapping happens where the worker reads data, not in a hook in the main process.
3. The torch `DataLoader` does the merging: `collate_fn` is the identity function by default, and merging samples is left to the model; `set_processor(processor_cls, **kwargs)` sets an `InputProcessor` as the `collate_fn`. With a processor, the reduction follows the `InputProcessor`'s task type; see [InputProcessor](../Task%20Processor/InputProcessor.md).
4. During iteration, the number of samples handed to the training loop is recorded for the checkpoint to save.

`worker_init_fn` is derived from `data_seed`, the data rank, and the worker id; each worker's RNG is different and reproducible.

## Methods

| Method | Description |
|---|---|
| `__iter__()` | Returns this rank's batch iterator |
| `__len__()` | Number of batches |
| `set_epoch(epoch)` | Call once before iterating each epoch. Without the call, every epoch has the same order, derived from the seed; the dataloader does not count epochs itself |
| `set_processor(processor_cls, **kwargs)` | Sets `collate_fn`; `processor_cls` can be a class name, a plugin id, a class, an instance, or a callable |
| `get_state()` | `{'version': 2, 'epoch', 'offset', 'consumed_train_samples', 'data_seed', ...}`; JSON-serializable, put into the checkpoint |
| `load_state(state)` | Restores to the position the next iteration should continue from; supports version 1 (cumulative sample count only) and 2 |
| `skip_consumed_samples(n)` | Resume entry point for old checkpoints that stored only the cumulative sample count; back-computes the epoch and offset from `n` |
| `resume_from_checkpoint(consumed_train_samples, **kwargs)` | Alias of `skip_consumed_samples` |

The `batch` returned by iteration is a reference handle under Ray. It is transferred and unpacked only at the worker that uses it, and takes up no driver memory.

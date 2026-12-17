# Lazy-Loading Dataset

LazyDataset is a variant of `Dataset`. It defers expensive operations such as preprocessing and encoding to `__getitem__` time, which avoids out-of-memory problems on large-scale or multimodal datasets.

## Key Differences from Dataset

| Operation | Dataset | LazyDataset |
|------|---------|-------------|
| `map` | Runs on all data immediately | Records the operation and runs it per sample in `__getitem__` |
| `filter` | Runs immediately | Runs immediately (same as Dataset; needs to build an index mapping) |
| `mix_dataset` | Merges datasets immediately | Records the strategy; index resolution is deferred |
| `encode` | Encodes all data immediately | Records a flag and encodes per sample in `__getitem__` |

## Lazy Map

When `map` is called, LazyDataset records the preprocessing function instead of running it:

```python
from twinkle.dataset import LazyDataset, DatasetMeta

dataset = LazyDataset(DatasetMeta(dataset_id='ms://xxx/xxx'))
dataset.add_dataset(DatasetMeta(dataset_id='ms://yyy/yyy'))

# Per-dataset preprocessing (before mixing)
dataset.map(preprocess_fn_a, dataset_meta=DatasetMeta(dataset_id='ms://xxx/xxx'))
dataset.map(preprocess_fn_b, dataset_meta=DatasetMeta(dataset_id='ms://yyy/yyy'))

dataset.mix_dataset()

# Global preprocessing (after mixing; applies to all data)
dataset.map(global_preprocess_fn)
```

- **Before mixing**: `map` is recorded per dataset, so different datasets can have different preprocessing flows.
- **After mixing**: `map` is recorded globally and applies uniformly to all data.
- All map operations run in `__getitem__` in registration order.

## Lazy Mix

`mix_dataset` supports two strategies:

```python
dataset.mix_dataset(interleave=True)   # Round-robin interleave (default)
dataset.mix_dataset(interleave=False)  # Sequential concatenation
```

- **Interleave**: takes data from each dataset in round-robin order; shorter datasets loop.
- **Concatenate**: accesses in order: all data of dataset A first, then dataset B.

## Lazy Encode

Calling `encode` only marks that encoding is needed; the actual `template.encode()` runs in `__getitem__`:

```python
dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B', max_length=512)
dataset.encode()
```

> Note: LazyDataset does not support `truncation_strategy='split'`, because splitting may produce multiple outputs from a single piece of data.

## Eager Filter

Unlike the other operations, `filter` runs immediately, because it needs to build the index mapping of valid data items in advance:

```python
dataset.filter(filter_fn, dataset_meta=DatasetMeta(dataset_id='ms://xxx/xxx'))
```

## Remote Execution

LazyDataset has the `@remote_class` decorator and can run in a Ray Worker, same as `Dataset`.

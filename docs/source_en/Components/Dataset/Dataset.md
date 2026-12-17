# Basic Dataset Component

## DatasetMeta

An open-source community dataset can be defined by three fields:

- Dataset name: the dataset ID, for example `swift/self-cognition`.
- Subset name: a dataset may contain several subsets, and each subset may have a different format.
- Subset split: common splits include train/test, used for training, validation, etc.

Using the datasets library from the Hugging Face community, here is an example of loading a dataset:

```python
from datasets import load_dataset
train_data = load_dataset("glue", "mrpc", split="train")
```

In Twinkle's dataset input, the `DatasetMeta` class expresses the input data format. The class contains:

```python
@dataclass
class DatasetMeta:
    dataset_id: str = ''      # Dataset ID or local path
    subset_name: str = 'default'
    split: str = 'train'
    data_slice: Iterable = None
    data: Any = None          # In-process data source
```

The first three fields correspond to the dataset name, the subset name, and the split. `data_slice` is the range of data to select, for example:

```python
dataset_meta = DatasetMeta(dataset_id='swift/self-cognition', data_slice=range(100))
```

When `data_slice` goes out of range, sampling repeats along the dataset length, so you do not need to truncate it yourself; it has no effect on streaming datasets.

`data` supplies in-process data directly, with no download: `List[Dict]` (by row), `Dict[str, List]` (by column), a callable that returns a generator (arguments bound with `functools.partial`; `streaming` decides between the streaming and non-streaming path), or an already-constructed HF `Dataset` / `IterableDataset`. At least one of `dataset_id` and `data` must be given. `get_id()` joins the three into the key used inside `Dataset` (`<dataset_id>:<subset_name>:<split>`), and this is what gets matched when a subset is later located by `DatasetMeta`.

## Dataset

Twinkle's Dataset is a thin wrapper over the actual dataset. It covers downloading, loading, mixing, preprocessing, encoding, and other operations.

1. Loading a dataset

```python
from twinkle.dataset import Dataset, DatasetMeta

dataset = Dataset(DatasetMeta(dataset_id='ms://swift/self-cognition', data_slice=range(1500)))
```
The `ms://` prefix means the dataset is downloaded from the ModelScope community; replacing it with `hf://` downloads from the Hugging Face community. Without a prefix, the default is the Hugging Face community. You can also pass a local path:

```python
from twinkle.dataset import Dataset, DatasetMeta

dataset = Dataset(DatasetMeta(dataset_id='my/custom/dataset.jsonl', data_slice=range(1500)))
```

If you use a local path or local file, follow these notes:

1. If you use a local dataset file, pass a single file path (an absolute path is best, to avoid relative path errors); passing a list is not supported.
2. If you use a local directory, make sure the files in the directory have the same data structure and file extension.
3. We use the `datasets` library to load data; for the supported extensions see [the Hugging Face datasets libraries reference](https://huggingface.co/docs/hub/datasets-libraries).

2. Setting the template

The Template component converts raw string/image multimodal data into model-input tokens. A dataset can set a Template to do the `encode` step.

```python
dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B', max_length=512)
```

set_template accepts `kwargs` (for example `max_length` in the example), which are used as the `Template`'s constructor arguments.

3. Adding datasets

```python
dataset.add_dataset(DatasetMeta(dataset_id='ms://xxx/xxx', data_slice=range(1000)))
```

`add_dataset` adds other datasets on top of the existing one; call `mix_dataset` afterwards to mix them.

4. Preprocessing the data

Preprocessing (ETL) is an important step for cleaning and standardizing data. For example, the raw data is:

```json
{
  "query": "some query here",
  "response": "some response with extra info",
}
```

`response` may contain non-standard content that must be filtered and repaired before training, and converted into Twinkle's standard format:

```python
from twinkle.dataset import DatasetMeta

def preprocess_row(row) -> dict:
    # row is a dict batched by column: {'query': [...], 'response': [...]}; returns a dict of the same shape
    queries, responses = [], []
    for query, response in zip(row['query'], row['response']):
        if not query or not response:
            continue                                # Leaving a row out of the result columns filters it out
        responses.append(_do_some_fix_on_response(response))
        queries.append(query)
    return {'messages': [[{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r}]
                        for q, r in zip(queries, responses)]}

dataset.map(preprocess_row, dataset_meta=DatasetMeta(dataset_id='ms://xxx/xxx'))
```

`map` always calls `datasets.map` with `batched=True` (one sample may expand into several). The function receives a dict batched by column and returns a dict of the same shape. `preprocess_func` can also be the class name, an instance, or the plugin name of a `Preprocessor`; `init_args` are its constructor arguments. `**kwargs` are passed as is to `datasets.map` (`remove_columns`, `num_proc`, etc.). `load_from_cache_file` defaults to `False`: using a stale cache after the dataset has changed causes problems that are hard to diagnose. You can set it to `True` explicitly when the data is large and rarely changes; for streaming datasets the argument is removed automatically.

When several datasets have been added and `mix_dataset` has not been called yet, `dataset_meta` must be given to specify which one to process; with only one dataset it can be omitted.

`filter(filter_func, dataset_meta=None, init_args=None, **kwargs)` works the same way, called row by row with `batched=False`; rows for which it returns `False` are dropped. `filter_func` can also be the class name or plugin name of a `DataFilter`.

`cast_column(column, decode=True)` converts a column (image bytes, for example) into the value decoded by the HF `Feature`, for the template to use when encoding multimodal input.

5. Mixing datasets

After `add_dataset` adds several datasets, mix them with `mix_dataset`:

```python
dataset.mix_dataset()                     # HF interleave_datasets interleaving; stops once any subset is exhausted
dataset.mix_dataset(interleave=False)    # concatenate_datasets, sequential concatenation
```

All subsets must be either streaming or non-streaming. When non-streaming, datasets with the same column names but different types are first `cast` to the first dataset's `features`.

6. Encoding the dataset

Before the data enters the model it must be converted into tokens and the extra fields training needs. `Template` does this step:

```python
dataset.encode()                               # Applies to all datasets regardless of DatasetMeta
dataset.encode(add_generation_prompt=True)   # Append the assistant generation prefix, for sampling / inference
dataset.encode(num_proc=8)                     # Single process by default; use multiple processes for large data
```

`encode` calls `template.batch_encode` with `batched=True`, then filters out samples whose `input_ids` are empty. `check()` does the same thing with `template.batch_check` but only filters and does not encode; it is used to validate data before training.

7. Saving the dataset

```python
dataset.save_as('out/data.jsonl')                   # jsonl / json / csv / parquet, inferred from the extension
dataset.save_as('out/data.jsonl', mode='training')  # Write while training; call dataset.flush_save() when training ends
```

When several datasets are loaded, `mix_dataset` must be called first.

8. Getting the data

Like an ordinary dataset, Twinkle's `Dataset` can be used through indexing.

```python
trajectory = dataset[0]
length = len(dataset)
```

9. Remote execution support

`Dataset` is marked `@remote_class(execute='first')` and can run in Ray; data-related methods run and load only on the first worker:

```python
dataset = Dataset(..., remote_group='actor_group')
dataset.map(...)
```

Overall flow: construct the dataset (pass `remote_group` under Ray) → `set_template` → `map` / `filter` preprocessing → `mix_dataset` when there are several datasets → `encode` → hand over to the `DataLoader`. `LazyDataset` defers `map` / `encode` until read time, and `PackingDataset` packs by length after `encode`; see their respective pages.

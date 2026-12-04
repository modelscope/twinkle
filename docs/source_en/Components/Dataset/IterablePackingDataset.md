# Streaming Fixed-Length Packing Dataset

`IterablePackingDataset`, like `PackingDataset`, is used for automatic concatenation and packing of a dataset. The difference is that `IterablePackingDataset` is suited to streaming reads on large datasets or in multimodal scenarios.

```python
from twinkle.dataset import IterablePackingDataset

dataset = IterablePackingDataset(
    DatasetMeta(...),
    packing_interval=128,    # One packing window per 128 rows
    packing_num_proc=1,      # Number of packing processes
    cyclic=False,            # When True, loop back to the start once the data is exhausted, for repeated reads in streaming training
)
dataset.set_template('Qwen3_5Template', max_length=2048)   # Required; each sample is encoded and then packed inside the worker
dataset.pack_dataset()       # Start the background packing worker; iteration then yields packed samples
```

Packing runs in a separate worker process over windows of `packing_interval` rows; the main process takes packed bins from a queue. `truncation_strategy='split'` is not supported; `close()` stops the worker.

This dataset also has the `@remote_class` decorator and can run in a Ray worker.

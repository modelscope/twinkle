# Fixed-Length Packing Dataset

A packing dataset concatenates variable-length data to a specified length. For example:

The dataset contains 4 samples of length 5, and the max_length of the Template component accepts a length of 10. The packing dataset prefetches the data and concatenates it into 2 samples of length 10.

```text
ABCDE
FGHIJ
KLMNO
PQRST
```

is converted to
```text
ABCDEFGHIJ
KLMNOPQRST
```
Note that this concatenation happens after `encode`, that is, on the actual model input length. In the flow, the dataset does the following:

1. Takes out `buffer length` samples
2. Encodes these samples
3. Runs the automatic packing algorithm on the lengths of the samples to find an optimal solution that minimizes the number of batches and brings each sample's length closest to `max_length`
4. Adds the `position_ids` field to distinguish different samples.

The resulting data format looks like:

```json
{
  "input_ids": [1,2,3,4,5,6,7,8,9,10],
  "position_ids": [0,1,2,3,4,0,1,2,3,4]
}
```

In usage, the dataset differs from `Dataset` as follows:

1. A `Template` must be set
2. After calling `encode`, call the `pack_dataset` method to do the final packing

```python
from twinkle.dataset import PackingDataset

dataset = PackingDataset(DatasetMeta(...), packing_num_proc=8)   # Number of packing processes, default 1
dataset.set_template('Qwen3_5Template', max_length=2048)          # Packing target length is template.max_length, 2048 if unset
dataset.map(...)
dataset.encode()                                                  # Requires the dataset to have the input_ids and length columns
dataset.pack_dataset()
```

Packing algorithm: every `PACKING_BATCH_SIZE=1000` samples form a window. `binpacking.to_constant_volume` packs them by weight (the total token length of each sample) into bins of at most `max_length`; samples that do not fit in the window are left for the next window. The samples are split into contiguous segments according to `packing_num_proc`, and multiple processes pack in parallel; the results are concatenated in segment order. `__getitem__` concatenates the fields with the same name across the rows in one bin along the sequence dimension (`position_ids` and `mm_token_type_ids` are concatenated as well); `__len__` is the number of bins. Both require `pack_dataset()` to be called first.

This dataset also has the `@remote_class` decorator and can run in a Ray worker.

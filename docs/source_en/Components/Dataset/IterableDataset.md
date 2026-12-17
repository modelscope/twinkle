# Streaming Dataset

A streaming dataset loads the data as a stream. It is generally used for very large datasets or multimodal datasets to save memory. A streaming dataset has no index or length and can only be accessed through an iterator.

Twinkle's streaming dataset has the same methods as `Dataset`. But `__getitem__` and `__len__` raise `NotImplementedError` directly, so it can only be accessed through iteration:

```python
from twinkle.dataset import IterableDataset, DatasetMeta

dataset = IterableDataset(DatasetMeta(...))
trajectory = next(iter(dataset))
```

The streaming dataset also has the `@remote_class` decorator and can run in a Ray worker.

# Filter

A filter decides row by row whether a sample is kept, and runs through `dataset.filter`. `filter` is always called with `batched=False`, so a filter receives a **single-row dict** and returns a `bool`; rows that return `False` are dropped.

```python
from twinkle.preprocessor import DataFilter

class MyFilter(DataFilter):

    def __call__(self, row) -> bool:
        return bool(row.get('query')) and bool(row.get('response'))

dataset.filter(MyFilter)
dataset.filter('ms://MyGroup/MyFilter')
```

You can also write a plain function directly:

```python
def my_custom_filter(row):
    return len(row['response']) > 0

dataset.filter(my_custom_filter)
```

Filtering can happen before or after preprocessing, and the two can be combined:

```python
dataset.filter(...)      # drop dirty data first
dataset.map(...)         # then normalize
dataset.filter(...)      # filter once more after normalizing
```

> Distinguish the two `Filter` classes: `DataFilter` is the row-by-row boolean filter for `dataset.filter`; `twinkle.preprocessor.Filter` is the row-selection step of the quality pipeline (it implements `keep(row)` and returns `(kept, dropped)`), see [Preprocessor](Preprocessor.md).

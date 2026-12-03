# Preprocessor

A preprocessor does data ETL: it turns raw, uncleaned data into a standard format. It runs through `dataset.map`, and `map` is always called with `batched=True`, so a preprocessor receives a **column-batched dict** (`{'query': [...], 'response': [...]}`) and returns a dict of the same shape.

## Shape for dataset.map

```python
from twinkle.preprocessor import Preprocessor

class MyProcessor(Preprocessor):

    def __call__(self, rows):
        rows = self.map_col_to_row(rows)          # column dict -> list of rows
        rows = [self.preprocess(row) for row in rows]
        return self.map_row_to_col(rows)          # list of rows -> column dict

    def preprocess(self, row):
        return Trajectory(messages=[...])         # one Trajectory per sample
```

`map_col_to_row` / `map_row_to_col` are static conversion methods provided by the base class. The number of outputs may differ from the number of inputs: rows that are not written to the result columns are filtered out, and one input can also expand into several. Built-in processors (`SelfCognitionProcessor`, `GSM8KProcessor`, etc.) all have this shape, see [Built-in preprocessors](Built-in-Preprocessors.md).

```python
dataset.map('SelfCognitionProcessor', model_name='some-model', model_author='some-author')
dataset.map(MyProcessor)                          # pass the class
dataset.map(MyProcessor())                        # pass an instance
dataset.map('ms://MyGroup/MyProcessor')           # Hub plugin
```

`init_args` holds the constructor arguments; you can also write a plain function instead of a class:

```python
def my_preprocessor(rows):                        # rows is a column-batched dict
    ...
    return {'messages': [...]}

dataset.map(my_preprocessor)
```

## Base-class pipeline contract

The base-class `Preprocessor.__call__` returns two lists of rows, `(kept, dropped)`, for use by the twinkle_agentic quality pipeline (`QualityPreprocessor`): the pipeline records the dropped rows, converts the kept rows back to column storage and hands them to the next step. Two subclasses split this contract into single-row methods:

| Class | Method it implements | Behavior |
|---|---|---|
| `Mapper` | `map(row) -> row` | Only rewrites and drops no rows; returns `(rows, [])` |
| `Filter` | `keep(row) -> bool` | Selects rows; dropped rows are returned with the reason label from `drop_reason(row)` |

When used with `dataset.map`, override `__call__` as above to return a column dict; the base class's tuple return is for the pipeline and cannot be fed to HF `datasets.map` directly.

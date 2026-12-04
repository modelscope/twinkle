# Filter

过滤器逐行判断一条样本是否保留，通过 `dataset.filter` 运行。`filter` 固定以 `batched=False` 调用，所以过滤器收到的是**单行 dict**，返回 `bool`，`False` 的行被丢弃。

```python
from twinkle.preprocessor import DataFilter

class MyFilter(DataFilter):

    def __call__(self, row) -> bool:
        return bool(row.get('query')) and bool(row.get('response'))

dataset.filter(MyFilter)
dataset.filter('ms://MyGroup/MyFilter')
```

也可以直接写普通函数：

```python
def my_custom_filter(row):
    return len(row['response']) > 0

dataset.filter(my_custom_filter)
```

过滤可以发生在预处理之前或之后，组合使用：

```python
dataset.filter(...)      # 先去掉脏数据
dataset.map(...)         # 再标准化
dataset.filter(...)      # 标准化后再筛一次
```

> 注意区分两个 `Filter`：`DataFilter` 是 `dataset.filter` 的逐行布尔过滤器；`twinkle.preprocessor.Filter` 是质量流水线的选行步骤（实现 `keep(row)`，返回 `(kept, dropped)`），见 [Preprocessor](Preprocessor.md)。

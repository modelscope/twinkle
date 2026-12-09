# Preprocessor

预处理器做数据 ETL：把原始、未清洗的数据转成标准格式。它通过 `dataset.map` 运行，`map` 固定以 `batched=True` 调用，所以预处理器收到的是**按列分批的 dict**（`{'query': [...], 'response': [...]}`），返回同形状的 dict。

## 用于 dataset.map 的形态

```python
from twinkle.preprocessor import Preprocessor

class MyProcessor(Preprocessor):

    def __call__(self, rows):
        rows = self.map_col_to_row(rows)          # 列存 dict -> 行列表
        rows = [self.preprocess(row) for row in rows]
        return self.map_row_to_col(rows)          # 行列表 -> 列存 dict

    def preprocess(self, row):
        return Trajectory(messages=[...])         # 一条样本一个 Trajectory
```

`map_col_to_row` / `map_row_to_col` 是基类提供的静态转换方法。输出条数可以与输入不同：不写入结果列的行即被过滤，一条输入也可以展开成多条。内置处理器（`SelfCognitionProcessor`、`GSM8KProcessor` 等）都是这个形态，见 [内置预处理器](Built-in-Preprocessors.md)。

```python
dataset.map('SelfCognitionProcessor', model_name='some-model', model_author='some-author')
dataset.map(MyProcessor)                          # 传类
dataset.map(MyProcessor())                        # 传实例
dataset.map('ms://MyGroup/MyProcessor')           # Hub 插件
```

`init_args` 是构造参数；也可以直接写普通函数代替类：

```python
def my_preprocessor(rows):                        # rows 是按列分批的 dict
    ...
    return {'messages': [...]}

dataset.map(my_preprocessor)
```

## 基类的流水线契约

`Preprocessor.__call__` 的基类签名是 `(kept, dropped)` 两个行列表，供 twinkle_agentic 的质量流水线（`QualityPreprocessor`）使用：流水线记录被丢弃的行、把保留的行重新列存后交给下一步。两个子类把这条契约拆成单行方法：

| 类 | 实现的方法 | 行为 |
|---|---|---|
| `Mapper` | `map(row) -> row` | 只改写、不丢行，返回 `(rows, [])` |
| `Filter` | `keep(row) -> bool` | 选行；被丢的行带上 `drop_reason(row)` 的原因标签返回 |

走 `dataset.map` 时要像上面那样覆盖 `__call__` 返回列存 dict；基类的元组返回是给流水线用的，不能直接喂给 HF `datasets.map`。

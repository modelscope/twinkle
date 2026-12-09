# 基本数据集组件

## DatasetMeta

开源社区的数据集可以由三个字段定义：

- 数据集名称：代表了数据集 ID，例如 `swift/self-cognition`。
- 子数据集名称：一个数据集可能包含了多个子数据集，而且每个子数据集格式可能不同。
- 子数据集分片：常见分片有 train/test 等，用于训练、验证等。

使用 Hugging Face 社区的 datasets 库可以看到一个加载数据集的例子：

```python
from datasets import load_dataset
train_data = load_dataset("glue", "mrpc", split="train")
```

在 Twinkle 的数据集输入中，使用 `DatasetMeta` 类来表达输入数据格式。该类包含：

```python
@dataclass
class DatasetMeta:
    dataset_id: str = ''      # 数据集 ID 或本地路径
    subset_name: str = 'default'
    split: str = 'train'
    data_slice: Iterable = None
    data: Any = None          # 进程内数据源
```

前三个字段分别对应了数据集名称、子数据集名称、split。`data_slice` 是要选择的数据范围，例如：

```python
dataset_meta = DatasetMeta(dataset_id='swift/self-cognition', data_slice=range(100))
```

`data_slice` 越界时按数据集长度重复取样，不必自己截断；对流式数据集无效。

`data` 直接给进程内数据，不下载：`List[Dict]`（按行）、`Dict[str, List]`（按列）、返回生成器的 callable（参数用 `functools.partial` 绑定，`streaming` 决定走流式还是非流式），或已构造好的 HF `Dataset` / `IterableDataset`。`dataset_id` 与 `data` 至少给一个。`get_id()` 把三者拼成 `Dataset` 内部的键（`<dataset_id>:<subset_name>:<split>`），后续按 `DatasetMeta` 定位子数据集时匹配的就是它。

## Dataset

Twinkle 的 Dataset 是实际数据集的浅封装，包含了下载、加载、混合、预处理、encode 等操作。

1. 数据集的加载

```python
from twinkle.dataset import Dataset, DatasetMeta

dataset = Dataset(DatasetMeta(dataset_id='ms://swift/self-cognition', data_slice=range(1500)))
```
数据集的 `ms://` 前缀代表了从 ModelScope 社区下载，如果替换为 `hf://` 会从 Hugging Face 社区下载。如果没有前缀则默认从 Hugging Face 社区下载。你也可以传递一个本地路径：

```python
from twinkle.dataset import Dataset, DatasetMeta

dataset = Dataset(DatasetMeta(dataset_id='my/custom/dataset.jsonl', data_slice=range(1500)))
```

如果使用本地路径或本地文件，请遵循以下说明：

1. 如果使用的是本地数据集文件，请传入单个文件路径（最好使用绝对路径以避免相对路径错误），不支持传入列表。
2. 如果使用的是本地目录，请确保目录中的文件具有相同的数据结构和文件扩展名。
3. 我们使用 `datasets` 库进行数据加载，支持的扩展名请查看 [此处](https://huggingface.co/docs/hub/datasets-libraries)。

2. 设置 template

Template 组件是负责将字符串/图片多模态原始数据转换为模型输入 token 的组件。数据集可以设置一个 Template 来完成 `encode` 过程。

```python
dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B', max_length=512)
```

set_template 方法支持传入 `kwargs`（例如例子中的 `max_length`），作为 `Template` 的构造参数使用。

3. 增加数据集

```python
dataset.add_dataset(DatasetMeta(dataset_id='ms://xxx/xxx', data_slice=range(1000)))
```

`add_dataset` 可以在已有数据集基础上增加其他数据集，并在后续调用 `mix_dataset` 将它们混合起来。

4. 预处理数据

预处理数据（ETL）过程是数据清洗和标准化的重要流程。例如原始数据是：

```json
{
  "query": "some query here",
  "response": "some response with extra info",
}
```

`response` 可能含不规范的内容，训练前要过滤修复，并换成 Twinkle 标准格式：

```python
from twinkle.dataset import DatasetMeta

def preprocess_row(row) -> dict:
    # row 是一列一批的 dict：{'query': [...], 'response': [...]}，返回同形状的 dict
    queries, responses = [], []
    for query, response in zip(row['query'], row['response']):
        if not query or not response:
            continue                                # 不写入结果列即过滤掉该行
        responses.append(_do_some_fix_on_response(response))
        queries.append(query)
    return {'messages': [[{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r}]
                        for q, r in zip(queries, responses)]}

dataset.map(preprocess_row, dataset_meta=DatasetMeta(dataset_id='ms://xxx/xxx'))
```

`map` 固定以 `batched=True` 调用 `datasets.map`（一条样本可能展开成多条），函数收到的是按列分批的 dict，返回同形状的 dict。`preprocess_func` 也可以是 `Preprocessor` 的类名、实例或插件名，`init_args` 是其构造参数。`**kwargs` 原样传给 `datasets.map`（`remove_columns`、`num_proc` 等）；`load_from_cache_file` 默认 `False`，数据集变了却仍用缓存会造成难以排查的问题，数据大且不常变时可以显式设为 `True`，流式数据集会自动去掉该参数。

传了多个数据集而尚未 `mix_dataset` 时须给 `dataset_meta` 指定处理哪一个；只有一个数据集时可省略。

`filter(filter_func, dataset_meta=None, init_args=None, **kwargs)` 同理，以 `batched=False` 逐行调用，返回 `False` 的行被丢弃；`filter_func` 也可以是 `DataFilter` 的类名或插件名。

`cast_column(column, decode=True)` 把一列（例如图片字节）换成 HF `Feature` 解码后的值，供模板编码多模态输入使用。

5. 混合数据集

`add_dataset` 增加多个数据集后，用 `mix_dataset` 混合：

```python
dataset.mix_dataset()                     # HF interleave_datasets 交错，任一子数据集耗尽即停止
dataset.mix_dataset(interleave=False)    # concatenate_datasets，顺序拼接
```

全部子数据集须同为流式或同为非流式。非流式时列名相同但类型不同的数据集会先 `cast` 到第一个数据集的 `features`。

6. 编码数据集

数据集进入模型前要转成 token 及训练所需的附加字段，这一步由 `Template` 完成：

```python
dataset.encode()                               # 作用于全部数据集，不区分 DatasetMeta
dataset.encode(add_generation_prompt=True)   # 追加 assistant 生成前缀，供采样 / 推理用
dataset.encode(num_proc=8)                     # 默认单进程，数据量大时开多进程
```

`encode` 以 `batched=True` 调用 `template.batch_encode`，再过滤掉 `input_ids` 为空的样本。`check()` 用 `template.batch_check` 做同样的事但只过滤、不编码，用于训练前校验数据。

7. 保存数据集

```python
dataset.save_as('out/data.jsonl')                   # jsonl / json / csv / parquet，按扩展名推断
dataset.save_as('out/data.jsonl', mode='training')  # 边训练边写，训练结束调用 dataset.flush_save()
```

加载了多个数据集时须先 `mix_dataset`。

8. 获取数据

同普通数据集一样，Twinkle 的 `Dataset` 可以通过索引来使用数据。

```python
trajectory = dataset[0]
length = len(dataset)
```

9. 远程运行支持

`Dataset` 标记 `@remote_class(execute='first')`，可以在 Ray 中运行，数据相关方法只在第一个 worker 上运行和加载：

```python
dataset = Dataset(..., remote_group='actor_group')
dataset.map(...)
```

整体流程：构造数据集（Ray 下传 `remote_group`）→ `set_template` → `map` / `filter` 预处理 → 多个数据集时 `mix_dataset` → `encode` → 交给 `DataLoader`。`LazyDataset` 把 `map` / `encode` 推迟到读取时执行，`PackingDataset` 在 `encode` 后按长度打包，见各自页面。

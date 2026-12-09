# 固定长度装箱数据集

装箱数据集用于将不定长的数据拼接到指定长度。例如：

数据集中包含 4 条长度为 5 的数据，而 Template 的组件 max_length 可接受长度为 10，则装箱数据集会将数据预取出来，并拼接成为 2 条长度为 10 的样本。

```text
ABCDE
FGHIJ
KLMNO
PQRST
```

会被转换为
```text
ABCDEFGHIJ
KLMNOPQRST
```
注意这种拼接是在 `encode` 之后的，即实际的模型输入长度上。在流程中，数据集会进行如下操作：

1. 取出 `buffer length` 个样本
2. 对这些样本进行 encode
3. 根据每个样本的长度进行自动装箱算法计算，寻找一个最优解，使批数量最小，每个样本的长度最接近 `max_length`
4. 增加 `position_ids` 字段以区分不同样本。

最后形成的数据格式类似：

```json
{
  "input_ids": [1,2,3,4,5,6,7,8,9,10],
  "position_ids": [0,1,2,3,4,0,1,2,3,4]
}
```

数据集的使用上和 `Dataset` 有以下区别：

1. 必须设置 `Template`
2. 调用 `encode` 之后需要调用 `pack_dataset` 方法来进行最后的装箱

```python
from twinkle.dataset import PackingDataset

dataset = PackingDataset(DatasetMeta(...), packing_num_proc=8)   # 装箱进程数，默认 1
dataset.set_template('Qwen3_5Template', max_length=2048)          # 装箱目标长度取 template.max_length，未设为 2048
dataset.map(...)
dataset.encode()                                                  # 需要数据集有 input_ids 与 length 两列
dataset.pack_dataset()
```

装箱算法：每 `PACKING_BATCH_SIZE=1000` 条为一个窗口，用 `binpacking.to_constant_volume` 按权重（每条样本的 token 总长）装到不超过 `max_length` 的箱中，窗口内装不完的样本留到下一个窗口；按 `packing_num_proc` 把样本连续分段，多进程并行装箱，结果按段顺序拼接。`__getitem__` 把同一箱内各行的同名字段沿序列维拼接（`position_ids`、`mm_token_type_ids` 同样拼接），`__len__` 是箱数，两者都要求先调用 `pack_dataset()`。

本数据集也有 `@remote_class` 装饰器，可以在 ray 的 worker 中运行。

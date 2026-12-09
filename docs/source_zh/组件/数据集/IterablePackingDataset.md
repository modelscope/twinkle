# 流式固定长度装箱数据集

`IterablePackingDataset` 和 `PackingDataset` 一样，同样用于数据集的自动拼接装箱。不同的是 `IterablePackingDataset` 适配于大数据集或多模态场景下的流式读取。

```python
from twinkle.dataset import IterablePackingDataset

dataset = IterablePackingDataset(
    DatasetMeta(...),
    packing_interval=128,    # 每 128 行为一个装箱窗口
    packing_num_proc=1,      # 装箱进程数
    cyclic=False,            # True 时数据读完后从头循环，供流式训练反复读取
)
dataset.set_template('Qwen3_5Template', max_length=2048)   # 必须设置；worker 内逐条编码后装箱
dataset.pack_dataset()       # 启动后台装箱 worker，之后迭代产出打包后的样本
```

装箱在独立的 worker 进程里按 `packing_interval` 行的窗口进行，主进程通过队列取已装好的箱；`truncation_strategy='split'` 不支持；`close()` 停止 worker。

本数据集也有 `@remote_class` 装饰器，可以在 ray 的 worker 中运行。

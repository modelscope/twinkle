# 构建指标

指标（`twinkle.metric.Metric`）在每个 optimizer step 累积训练循环送来的数据，在日志点聚合成一个 dict。它不是一个函数：`accumulate` 被 forward 多次调用，`calculate` 被日志点调用一次并返回结果，所以需要 `reset` 归零。

## 基类

```python
class Metric:

    def __init__(self, device_mesh, process_group, **kwargs):
        self.process_group = process_group
        self.device_mesh = device_mesh

    # 由于 microbatch 的存在，输入到 Metric 的 inputs 可能是个 List
    def accumulate(self, inputs: Union[InputFeature, List[InputFeature]], outputs, **kwargs): ...
    def calculate(self): ...
    def reset(self): ...

    def gather_results(self, local_results: List[Dict[str, Any]]):
        # device_mesh 与 process_group 都有时跨 DP 组 all_gather，否则原样返回
        ...
```

`gather_results` 把各 DP rank 的本地统计收到每个 rank 上，`calculate` 在聚合后的列表上算全局值；`device_mesh=None` 时退化为单进程。`calculate` 返回的 dict 直接并进训练日志，值用字符串格式化（`'0.85'`、`'12.3%'`）。

## 挂载到模型

```python
model.add_metric('GRPOMetric', is_training=True, epsilon=0.2)   # 按名称构造
model.add_metric(GRPOMetric, is_training=True, epsilon=0.2)      # 或传类
```

| 参数 | 含义 |
|---|---|
| `metric_cls` | `Metric` 子类或其注册名称，多余的关键字参数传给构造函数 |
| `is_training` | `True` 只挂训练状态，`False` 只挂评估状态，`None` 两边各挂一个新实例 |
| `adapter_name` | 挂到哪个优化器组，默认当前组 |
| `loss_key` | 只在该 loss 的 forward 之后累积；多 loss 训练时用 |

`TransformersModel` 默认自带 `LossMetric`、`Accuracy`、`TrainMetric`，训练与评估状态各一份；`TransformersModel` 的 `acc_strategy` 参数决定 `Accuracy` 的 `strategy`。`MegatronModel` 只带 `LossMetric` 与 `TrainMetric`，因为 `Accuracy` 还不接受 `List[InputFeature]`。`remove_metric(metric_type, adapter_name=None)` 删掉某类的实例。

## 调用链

每个 microbatch 的 forward 之后，`optimizer_group.accumulate_metrics` 对该状态的每个指标调用 `accumulate(status.inputs, status.outputs, **metric_kwargs)`。`metric_kwargs` 由两部分合成：forward 时的关键字参数原样透传（`old_logps`、`advantages`、`ref_outputs` 等），加上训练循环的状态 `lr`、`step`、`gradient_accumulation_steps`、`grad_norm`、`loss_reduction`。指标按自己需要的键取用，不认识的用 `**kwargs` 吞掉。

日志点调用 `model.calculate_metric(is_training)`，它先 `accumulate_metrics` 收尾最后一个 microbatch，`torch.empty_cache()` 释放缓存（聚合用到的 NCCL 通信器首次建立时要在缓存之外显存分配），再按挂载顺序 `results.update(metric.calculate())` 合并。同名键后者覆盖前者，所以 recipe 后加的指标可以覆盖默认指标的同名键（如 `train/n_trainable_tokens`）。

`calculate_metric` 聚合后清空 `status.inputs / outputs`，指标自己 `reset`。

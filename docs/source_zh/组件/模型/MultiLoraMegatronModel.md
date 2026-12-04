# MultiLoraMegatronModel

这个模型继承了MegatronModel，除提供了相同功能外，还提供了分时运行多个lora的能力，主要用于多租户训练。

```python
class MultiLoraMegatronModel:

    def __init__(
        self,
        model_id: str,
        config: Optional[PretrainedConfig] = None,
        ddp_config: Optional[Dict[str, Any]] = None,
        device_mesh: Optional[DeviceMesh] = None,
        mixed_precision: Literal['no', 'fp16', 'bf16'] = 'bf16',
        load_weights: bool = True,
        recompute_granularity: Optional[str] = 'full',
        recompute_method: Optional[str] = 'uniform',
        recompute_num_layers: Optional[int] = 1,
        recompute_modules: Optional[list] = None,
        max_loras: int = 5,
        max_r: int = 32,
        max_length: int = 8192,
        target_modules: Union[List[str], str] = 'all-linear',
        task: Optional[str] = None,
        task_head_loader: Optional[tuple] = None,
        num_labels: Optional[int] = None,
        **kwargs):
        ...

    ...
```

除了和基类相同的参数外，本类提供了几个额外参数用于多lora配置：
- max_loras: 最大lora的数量
- max_r: 最大的lora rank
- max_length: 最大的支持训练长度，输入 `input_ids` 超过它时抛 `ValueError`
- target_modules: LoRA 作用的模块，默认 `'all-linear'`
- task / task_head_loader / num_labels: 任务头配置，槽位在 DDP/FSDP wrap 之前预分配

之所以存在max_loras和max_r参数，是因为twinkle的多lora技术方案是在DDP wrap之前增加lora到`max_loras`个，防止后添加的lora无法接受DDP的管理。
正因如此，用户的r必须要小于等于max_r的配置，在实际训练时仅会使用lora的部分rank参与计算。

MultiLoraMegatronModel支持`@remote_class`注解，并且支持device_mesh，这意味着它可以运行在ray的worker中。

## 租户生命周期

与 transformers 版共用同一个 `MultiLora` 管理器，模型上的属性名是 `multi_adapter`：`acquire_lora(tenant, config)` 取槽位、`release_lora(tenant)` 释放并复位权重、`adapter(tenant)` 作作用域激活。API 细节与异常见 [MultiLoraTransformersModel](MultiLoraTransformersModel.md)。LoRA 槽位在 wrap 之前 patch 到全部 PP chunk 上；任务头槽位的宿主是最后一个 PP chunk（`model[-1]`，unwrap 后）。

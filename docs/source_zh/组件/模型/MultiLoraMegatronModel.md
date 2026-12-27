# MultiLoraMegatronModel

这个模型继承了 MegatronModel，除提供了相同功能外，还提供了分时运行多个 lora 的能力，主要用于多租户训练。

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

除了和基类相同的参数外，本类提供了几个额外参数用于多 lora 配置：
- max_loras: 最大 lora 的数量
- max_r: 最大的 lora rank
- max_length: 最大的支持训练长度，输入 `input_ids` 超过它时抛 `ValueError`
- target_modules: LoRA 作用的模块，默认 `'all-linear'`
- task / task_head_loader / num_labels: 任务头配置，槽位在 DDP/FSDP wrap 之前预分配

`add_adapter_to_model` 的 `modules_to_save` 仅接受分类/打分头名（`score`/`classifier`/`output_layer`、
`task_head`/`scoring_head`），与 transformers 版一致，其它名一律拒绝。统一头 checkpoint 格式
（头以 `modules_to_save` 键进 `adapter_model.safetensors`）见 [MultiLoraTransformersModel](MultiLoraTransformersModel.md)。

之所以存在 max_loras 和 max_r 参数，是因为 twinkle 的多 lora 技术方案是在 DDP wrap 之前增加 lora 到 `max_loras` 个，防止后添加的 lora 无法接受 DDP 的管理。
正因如此，用户的 r 必须要小于等于 max_r 的配置，在实际训练时仅会使用 lora 的部分 rank 参与计算。

MultiLoraMegatronModel 支持 `@remote_class` 注解，并且支持 device_mesh，这意味着它可以运行在 ray 的 worker 中。

## 租户生命周期

与 transformers 版共用同一个 `MultiLora` 管理器，模型上的属性名是 `multi_adapter`：`acquire_lora(tenant, config)` 取槽位、`release_lora(tenant)` 释放并复位权重、`adapter(tenant)` 作作用域激活。API 细节与异常见 [MultiLoraTransformersModel](MultiLoraTransformersModel.md)。LoRA 槽位在 wrap 之前 patch 到全部 PP chunk 上；任务头槽位的宿主是最后一个 PP chunk（`model[-1]`，unwrap 后）。

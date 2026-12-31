# MultiLoraTransformersModel

这个模型继承了 TransformersModel，除提供了相同功能外，还提供了分时运行多个 lora 的能力，主要用于多租户训练。

```python
class MultiLoraTransformersModel:

    def __init__(self,
                 model_cls: Optional[Union[Type[PreTrainedModel], str, Type[_BaseAutoModelClass]]] = None,
                 model_id: Optional[str] = None,
                 config: Optional[PretrainedConfig] = None,
                 device_mesh: Optional[DeviceMesh] = None,
                 mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
                 strategy: Literal['accelerate', 'native_fsdp'] = 'accelerate',
                 ddp_config: Dict[str, Any] = None,
                 fsdp_config: Dict[str, Any] = None,
                 lora_config: Dict[str, Any] = None,
                 grad_scaler_config: Dict[str, Any] = None,
                 memory_efficient_init: bool = False,
                 max_loras: int = 5,
                 max_r: int = 32,
                 max_length: int = 8192,
                 target_modules: Union[List[str], str] = 'all-linear',
                 task: Optional[str] = None,
                 task_head_loader: Optional[tuple] = None,
                 num_labels: Optional[int] = None,
                 model_loader: Optional[ModelLoaderProtocol] = None,
                 gradient_checkpointing: bool = True,
                 gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
                 acc_strategy: str = 'token',
                 model_arch: Optional[Dict[str, Any]] = None,
                 kernels: Optional[List[str]] = None,
                 **kwargs):
        ...

    ...
```

除了和基类相同的参数外，本类提供了几个额外参数用于多 lora 配置：
- max_loras: 最大 lora 的数量
- max_r: 最大的 lora rank
- max_length: 最大的支持训练长度，输入 `input_ids` 超过它时抛 `ValueError`
- target_modules: LoRA 作用的模块，默认 `'all-linear'`
- lora_config: 预分配槽位用的 LoRA 配置
- task / task_head_loader / num_labels: 任务头配置，头槽位同样在 DDP/FSDP wrap 之前预分配，释放时原地复位权重

**头 checkpoint 格式（统一）。** 租户训好的读出头以 PEFT `modules_to_save` 键写进 `adapter_model.safetensors`
（如 Qwen3.5 的 `base_model.model.score.weight`），头名登记在 `adapter_config.json` 的 `modules_to_save`，
与本地原生头 adapter 完全一致，远程训与本地训的 checkpoint 可互换。`add_adapter_to_model` 的
`modules_to_save` 仅接受头名（`score`/`classifier`/`output_layer`、`task_head`/`scoring_head`），其它名一律拒绝。

之所以存在 max_loras 和 max_r 参数，是因为 twinkle 的多 lora 技术方案是在 DDP wrap 之前增加 lora 到 `max_loras` 个，防止后添加的 lora 无法接受 DDP 的管理。
正因如此，用户的 r 必须要小于等于 max_r 的配置，在实际训练时仅会使用 lora 的部分 rank 参与计算。

MultiLoraTransformersModel 支持 `@remote_class` 注解，并且支持 device_mesh，这意味着它可以运行在 ray 的 worker 中。

## 租户生命周期

底层使用 `MultiLora` 管理器（`twinkle.model.multi_lora`）来处理租户 LoRA 槽位，模型上的属性名是 `multi_adapter`。关键 API：

### acquire_lora

为租户获取一个可用的 LoRA 槽位，返回内部槽位名：

```python
adapter_name = model.multi_adapter.acquire_lora('tenant_a', LoraConfig(r=16, lora_alpha=32))
```

- 同名租户已存在时抛 `ValueError`
- 所有槽位已被占用或 `config.r > max_r` 时抛 `RuntimeError`

### release_lora

释放租户的 LoRA 槽位，权重重置为初始状态：

```python
model.multi_adapter.release_lora('tenant_a')
```

租户不存在时静默返回 `None`，不抛错。

### 上下文管理器

使用 `adapter()` 进行作用域激活，退出时恢复原状；`disable_lora=True` 在该作用域内禁用 LoRA（走基模）：

```python
with model.multi_adapter.adapter('tenant_a') as name:
    output = model.forward(inputs)
```

### LoraTenant

每个槽位以 `LoraTenant` 数据类追踪：

```python
@dataclass
class LoraTenant:
    index: int                    # 槽位索引 (0..max_loras-1)
    adapter_name: str             # 内部名称（如 "lora_0"）
    config: LoraConfig            # 预分配配置（max_r）
    tenant_adapter_name: Optional[str] = None   # 面向用户的租户名（空闲时为 None）
    tenant_config: Optional[LoraConfig] = None  # 租户实际配置（空闲时为 None）
    lora_A_weights: Dict[str, torch.Tensor] = field(default_factory=dict)  # 释放时用于复位权重的初始 A 矩阵
```

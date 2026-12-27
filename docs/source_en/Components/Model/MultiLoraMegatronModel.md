# MultiLoraMegatronModel

This model inherits from MegatronModel. Besides providing the same functionality, it can also run multiple LoRAs in a time-shared manner, mainly for multi-tenant training.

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

Besides the arguments shared with the base class, this class provides a few extra arguments for the multi-LoRA configuration:
- max_loras: the maximum number of LoRAs
- max_r: the maximum LoRA rank
- max_length: the maximum supported training length; an `input_ids` input longer than this raises `ValueError`
- target_modules: the modules LoRA applies to, `'all-linear'` by default
- task / task_head_loader / num_labels: task head configuration; the slots are pre-allocated before the DDP/FSDP wrap

`modules_to_save` on `add_adapter_to_model` is accepted only for classification/scoring head names
(`score`/`classifier`/`output_layer`, `task_head`/`scoring_head`), the same as the transformers version;
any other name is refused. The unified head checkpoint format (head as `modules_to_save` keys in
`adapter_model.safetensors`) is described in [MultiLoraTransformersModel](MultiLoraTransformersModel.md).

The reason max_loras and max_r exist is that twinkle's multi-LoRA design adds up to `max_loras` LoRAs before the DDP wrap, which prevents LoRAs added later from escaping DDP management.
For this reason, the user's r must be less than or equal to the max_r setting, and during actual training only part of the LoRA ranks take part in the computation.

MultiLoraMegatronModel supports the `@remote_class` annotation and device_mesh, which means it can run in a Ray worker.

## Tenant lifecycle

It shares the same `MultiLora` manager as the transformers version, and the attribute name on the model is `multi_adapter`: `acquire_lora(tenant, config)` takes a slot, `release_lora(tenant)` releases it and resets the weights, and `adapter(tenant)` activates it as a scope. For API details and exceptions, see [MultiLoraTransformersModel](MultiLoraTransformersModel.md). LoRA slots are patched onto all PP chunks before the wrap; the host of the task-head slot is the last PP chunk (`model[-1]`, after unwrap).

# MultiLoraTransformersModel

This model inherits from TransformersModel. Besides providing the same functionality, it can also run multiple LoRAs in a time-shared manner, mainly for multi-tenant training.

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

Besides the arguments shared with the base class, this class provides a few extra arguments for the multi-LoRA configuration:
- max_loras: the maximum number of LoRAs
- max_r: the maximum LoRA rank
- max_length: the maximum supported training length; an `input_ids` input longer than this raises `ValueError`
- target_modules: the modules LoRA applies to, `'all-linear'` by default
- lora_config: the LoRA configuration used to pre-allocate slots
- task / task_head_loader / num_labels: task head configuration; head slots are likewise pre-allocated before the DDP/FSDP wrap, and weights are reset in place on release

**Head checkpoint format (unified).** A tenant's trained readout head is saved as PEFT `modules_to_save` keys
inside `adapter_model.safetensors` (e.g. `base_model.model.score.weight` for Qwen3.5), with the head name
registered in `adapter_config.json`'s `modules_to_save`, identical to a local native-head adapter, so
remote-trained and local-trained checkpoints interchange. `modules_to_save` on `add_adapter_to_model` is
accepted only for head names (`score`/`classifier`/`output_layer`, `task_head`/`scoring_head`); any other
name is refused.

The reason max_loras and max_r exist is that twinkle's multi-LoRA design adds up to `max_loras` LoRAs before the DDP wrap, which prevents LoRAs added later from escaping DDP management.
For this reason, the user's r must be less than or equal to the max_r setting, and during actual training only part of the LoRA ranks take part in the computation.

MultiLoraTransformersModel supports the `@remote_class` annotation and device_mesh, which means it can run in a Ray worker.

## Tenant lifecycle

Under the hood, the `MultiLora` manager (`twinkle.model.multi_lora`) handles tenant LoRA slots, and the attribute name on the model is `multi_adapter`. Key APIs:

### acquire_lora

Acquires an available LoRA slot for a tenant and returns the internal slot name:

```python
adapter_name = model.multi_adapter.acquire_lora('tenant_a', LoraConfig(r=16, lora_alpha=32))
```

- Raises `ValueError` if a tenant with the same name already exists
- Raises `RuntimeError` if all slots are occupied or `config.r > max_r`

### release_lora

Releases the tenant's LoRA slot and resets its weights to the initial state:

```python
model.multi_adapter.release_lora('tenant_a')
```

If the tenant does not exist, it silently returns `None` without raising an error.

### Context manager

Use `adapter()` for scoped activation; the previous state is restored on exit. `disable_lora=True` disables LoRA within that scope (the base model is used):

```python
with model.multi_adapter.adapter('tenant_a') as name:
    output = model.forward(inputs)
```

### LoraTenant

Each slot is tracked by a `LoraTenant` dataclass:

```python
@dataclass
class LoraTenant:
    index: int                    # slot index (0..max_loras-1)
    adapter_name: str             # internal name (e.g. "lora_0")
    config: LoraConfig            # pre-allocated configuration (max_r)
    tenant_adapter_name: Optional[str] = None   # user-facing tenant name (None when idle)
    tenant_config: Optional[LoraConfig] = None  # the tenant's actual configuration (None when idle)
    lora_A_weights: Dict[str, torch.Tensor] = field(default_factory=dict)  # initial A matrices, used to reset the weights on release
```

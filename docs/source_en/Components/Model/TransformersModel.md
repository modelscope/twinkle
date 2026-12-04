# TransformersModel

This model wraps a transformers LLM and can launch and train the model with FSDP2, DDP, and other strategies.

```python
class TransformersModel:

    def __init__(self,
                 model_cls: Optional[Union[Type[PreTrainedModel], str, Type[_BaseAutoModelClass]]] = None,
                 model_id: Optional[str] = None,
                 config: Optional[PretrainedConfig] = None,
                 device_mesh: Optional[DeviceMesh] = None,
                 mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
                 strategy: Literal['accelerate', 'native_fsdp', 'deepspeed'] = 'accelerate',
                 ddp_config: Dict[str, Any] = None,
                 fsdp_config: Dict[str, Any] = None,
                 grad_scaler_config: Dict[str, Any] = None,
                 memory_efficient_init: bool = False,
                 deepspeed_config: Dict[str, Any] = None,
                 model_loader: Optional[ModelLoaderProtocol] = None,
                 gradient_checkpointing: bool = True,
                 gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
                 vit_gradient_checkpointing: Optional[bool] = None,
                 vit_gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
                 model_arch: Optional[Dict[str, Any]] = None,
                 language_model_only: bool = False,
                 neftune_noise_alpha: Optional[float] = None,
                 acc_strategy: str = 'token',
                 new_special_tokens: Optional[List[str]] = None,
                 init_strategy: Optional[str] = None,
                 use_liger_kernel: bool = False,
                 liger_kernel_config: Optional[Dict[str, Any]] = None,
                 **kwargs):
        ...

    ...
```

- model_cls: which class to launch the model with; it can be a class, a class-name string, or an `AutoModel` class. When not passed, `architectures[0]` of the model config is used, falling back to `AutoModelForCausalLM`
- model_id: the model id
- config: the configuration used to launch the model
- device_mesh: the DeviceMesh
- mixed_precision: the mixed-precision setting, `bf16` by default. With GPUs of the 30 series or newer, keep it unchanged
- strategy: how to wrap the model for multi-GPU training: `accelerate` (default; accelerate's DDP / FSDP), `native_fsdp` (PyTorch native FSDP2), or `deepspeed`. When `fsdp_config['expert_parallel']` is set or `device_mesh.ep_size > 1`, it switches to native FSDP automatically. The transformers backend does not support pipeline parallel; `pp_world_size > 1` raises an error. Use the megatron backend for pp
- deepspeed_config: the DeepSpeed configuration when `strategy='deepspeed'`
- model_loader: a custom loader (`ModelLoaderProtocol`: `build_config` / `build_processor` / `build_model` plus `process_*` hooks) that takes over model construction. When not passed, config is loaded with `AutoConfig`, and the code shipped with the checkpoint is executed with `trust_remote_code=True`. Only do this with trusted checkpoints
- gradient_checkpointing: gradient checkpointing is enabled by default; `gradient_checkpointing_kwargs` is passed through to `model.gradient_checkpointing_enable`. `vit_gradient_checkpointing(_kwargs)` controls the vision tower separately
- model_arch: the list of module names for each model-structure role `{'language_model', 'vision_tower', 'aligner'}`, used by parameter grouping and per-role freezing. Required for `language_model_only`
- language_model_only: opt in to text-only training on a natively multimodal checkpoint (e.g. Qwen3.5). The `vision_tower` / `aligner` modules named by `model_arch` are deleted right after loading, so their weights are neither resident nor checkpointed. Preconditions are enforced where they can actually be checked:
  - `model_arch` must name the tower prefixes. If nothing is removed while the model really does carry a vision module, construction raises instead of leaving a silent no-op;
  - `set_template` refuses a multimodal template — its `_post_encode` reads the vision module on every forward (for Qwen3.5 use the plain `Template`, not `Qwen3_5Template`). At construction the group still holds the text-only default, so the template is checked when it is actually set;
  - saving the full model raises (the checkpoint would reload with a randomly initialized tower); saving a named LoRA adapter is allowed and warns that it only applies on a base loaded the same way. A server deployment with `train_mode: full` is rejected at startup for the same reason.
  The composite `hf_config` is kept, so the tower is absent at module level only. Sequence parallel is supported: the stripped model runs its standard text path.
- neftune_noise_alpha: the NEFTune noise coefficient; `None` disables it
- acc_strategy: how the default `Accuracy` metric is accumulated
- new_special_tokens: new special tokens; the vocabulary and embedding are extended at construction time
- init_strategy: re-initializes parameters that were initialized from config and have not had weights loaded (only parameters whose scale is non-finite or greater than 1e7 are processed)
- use_liger_kernel / liger_kernel_config: replace some operators with Liger Kernel
- ddp_config: the DDP configuration when strategy is `accelerate`; see [DDPKwargs](https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/dataclasses.py#L155)
- fsdp_config: the FSDP configuration when strategy is `accelerate`; see [FSDPConfig](https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/dataclasses.py#L1566). When strategy is `native_fsdp`, an additional `mixed_precision` sub-configuration is supported (a separate precision configuration whose fields correspond to FSDP2's [MixedPrecisionPolicy](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy)):
  - `param_dtype`: computation precision. Before forward/backward, FSDP casts the all-gathered full parameters to this precision for computation;
  - `reduce_dtype`: gradient reduction precision. Cross-GPU reduce-scatter accumulation is performed in this precision. Setting it to `fp32` reduces multi-GPU accumulation error at the cost of doubling the reduction communication volume (that is, "BF16 compute, FP32 reduce");
  - `output_dtype`: the precision that the forward output of each FSDP-wrapped unit is cast to.

  All three fields are optional, and the values support `'bf16'` / `'fp16'` / `'fp32'` (or the corresponding `torch.dtype`). A missing field falls back to the base precision determined by the top-level `mixed_precision` string, and with nothing configured the behavior is the same as in previous versions. For example:

  ```python
  TransformersModel(
      ...,
      strategy='native_fsdp',
      fsdp_config={'mixed_precision': {'reduce_dtype': 'fp32'}},  # BF16 compute, FP32 gradient reduction
  )
  ```

  Note: this sub-configuration only takes effect for `native_fsdp`. When expert parallel (EP) is enabled, gradient reduction of the expert group is always performed in `fp32` due to NCCL constraints.

  Constraint: the effective `output_dtype` must match `param_dtype` (or be omitted), otherwise `ValueError` is raised at construction. A mismatch introduces a dtype conversion at FSDP unit boundaries, and an inconsistent tensor dtype during gradient-checkpoint recomputation causes a training error. `reduce_dtype` only applies to gradient reduction and is not subject to this constraint.
- grad_scaler_config: the PyTorch grad_scaler initialization configuration; see [PyTorch's GradScaler constructor](https://github.com/pytorch/pytorch/blob/main/torch/cuda/amp/grad_scaler.py#L25)
- memory_efficient_init: whether to enable FSDP memory-efficient initialization. When enabled, only rank 0 loads the full weights and the other ranks obtain their shards through broadcast, which lowers the host memory and GPU memory peaks during initialization. `False` by default. Note: this optimization currently only applies to transformers <= 4.57.6; for transformers >= 5.0.0, it may cause negative performance impact.
- kwargs:
  - If you do not want to pass model config fields explicitly, you can put scattered configuration here. These arguments are later passed to `from_pretrained` or `from_config`.

TransformersModel supports the `@remote_class` annotation and device_mesh, which means it can run in a Ray worker.

Example:
```python
from twinkle.model import TransformersModel
from twinkle import DeviceMesh
from twinkle.dataloader import DataLoader
dataloader = DataLoader(...)
model = TransformersModel(model_id='ms://Qwen/Qwen3.5-4B', device_mesh=DeviceMesh.from_sizes(dp_size=2, fsdp_size=2), remote_group='actor')
model.add_adapter_to_model(...)
model.set_optimizer(..., adapter_name='...')
for data in dataloader:
  model.forward_backward(...)
  model.clip_grad_and_step(..., gradient_accumulation_steps=16)
```

## Checkpoint saving and resuming

`TransformersModel.save()` can save weights only, or save a training checkpoint that training can resume from.

- `model.save(name, save_optimizer=True, consumed_train_samples=...)` saves the weights, optimizer, scheduler, scaler, RNG state, and `trainer_state.json`.
- `model.resume_from_checkpoint(checkpoint_dir)` restores the full training state (weights, optimizer, scheduler, scaler, RNG) and returns `{'cur_step', 'consumed_train_samples', 'gradient_accumulation_steps'}`; `component_states` is returned as well if it was stored in the checkpoint.
- `model.resume_from_checkpoint(checkpoint_dir, resume_only_model=True)` loads weights only and does not restore the optimizer or training progress: the returned `cur_step` / `consumed_train_samples` are 0, `component_states` is an empty dict, and `gradient_accumulation_steps` is taken from the current configuration.
- `dataloader.resume_from_checkpoint(consumed_train_samples)` skips the samples already consumed.
- `dataloader.get_state()` returns `{'version': 2, 'epoch', 'offset', 'consumed_train_samples', 'data_seed', ...}`, which is saved together with the checkpoint. On resume, `dataloader.load_state(state)` returns exactly to the interrupted position; old checkpoints that only have the cumulative sample count use `skip_consumed_samples`.

For full-parameter training, restoring the model weights requires passing the checkpoint path directly as `model_id` when creating the `TransformersModel`, for example `TransformersModel(model_id='./output/fsdp2/last-checkpoint')`, and then calling `resume_from_checkpoint(...)` to restore the optimizer and training progress.

For a complete resume flow, including the dataloader logic that skips consumed data, refer to `cookbook/transformers/fsdp2.py`.

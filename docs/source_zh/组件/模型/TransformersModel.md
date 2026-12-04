# TransformersModel

这个模型封装了transformers的LLM，并可以使用FSDP2、DDP等方式启动并训练模型。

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

- model_cls: 使用哪个类拉起模型，可以是类、类名字符串或 `AutoModel` 类。不传时取模型 config 的 `architectures[0]`，再退到 `AutoModelForCausalLM`
- model_id: 模型id
- config: 拉起模型的配置
- device_mesh: DeviceMesh信息
- mixed_precision: 混合精度信息，默认`bf16`，如果有30系以上显卡建议维持不变
- strategy: 如何封装模型使用多卡训练：`accelerate`（默认，accelerate 的 DDP / FSDP）、`native_fsdp`（PyTorch 原生 FSDP2）、`deepspeed`。`fsdp_config['expert_parallel']` 或 `device_mesh.ep_size > 1` 时自动切到原生 FSDP。transformers 后端不支持流水线并行，`pp_world_size > 1` 报错，需要 pp 用 megatron 后端
- deepspeed_config: `strategy='deepspeed'` 时的 DeepSpeed 配置
- model_loader: 自定义加载器（`ModelLoaderProtocol`：`build_config` / `build_processor` / `build_model` 及 `process_*` 钩子），接管模型构造；不传时用 `AutoConfig` 加载 config，并会以 `trust_remote_code=True` 执行 checkpoint 自带的代码，只在信任的 checkpoint 上这样做
- gradient_checkpointing: 默认开启梯度检查点；`gradient_checkpointing_kwargs` 透传给 `model.gradient_checkpointing_enable`。`vit_gradient_checkpointing(_kwargs)` 单独控制视觉塔
- model_arch: 模型结构角色 `{'language_model', 'vision_tower', 'aligner'}` 对应的模块名列表，供参数分组与按角色冻结使用
- language_model_only: 在原生多模态 checkpoint（如 Qwen3.5）上做纯文本训练时开启。加载后会删除 `model_arch` 指定的 `vision_tower` / `aligner` 模块，其权重既不驻留显存也不写入 checkpoint。前置条件在真正可校验的位置强制执行：
  - `model_arch` 必须给出视觉塔前缀；若实际没有删除任何模块而模型确实带视觉模块，构造时直接报错，而不是静默失效；
  - `set_template` 会拒绝多模态模板——其 `_post_encode` 每次 forward 都会读取视觉模块（Qwen3.5 需使用普通 `Template` 而非 `Qwen3_5Template`）。构造时分组里仍是纯文本默认模板，因此在模板被设置时校验；
  - 保存全量模型会报错（否则重新加载时视觉塔被随机初始化）；保存具名 LoRA adapter 允许，但会警告它只能在同样配置加载的基座上使用。服务端 `train_mode: full` 部署会在启动时被拒绝。
  组合 `hf_config` 保持原样，视觉塔仅在模块层面被移除。支持序列并行：被裁剪的模型走标准纯文本路径。
- neftune_noise_alpha: NEFTune 噪声系数，`None` 不启用
- acc_strategy: 默认 `Accuracy` 指标的统计方式
- new_special_tokens: 新增的特殊 token，构造时扩展词表与 embedding
- init_strategy: 对从 config 初始化、尚未加载权重的参数做重新初始化（只处理尺度非有限或大于 1e7 的参数）
- use_liger_kernel / liger_kernel_config: 用 Liger Kernel 替换部分算子
- ddp_config: strategy为`accelerate`时的DDP配置，参见：[DDPKwargs](https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/dataclasses.py#L155)
- fsdp_config: strategy为`accelerate`时的FSDP配置，参见：[FSDPConfig](https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/dataclasses.py#L1566)。strategy为`native_fsdp`时额外支持`mixed_precision`子配置（独立精度配置，字段对应FSDP2的[MixedPrecisionPolicy](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy)）：
  - `param_dtype`: 计算精度。前向/反向前，FSDP将all-gather出的完整参数cast到该精度参与计算；
  - `reduce_dtype`: 梯度归约精度。跨卡reduce-scatter累加在该精度下进行，设为`fp32`可降低多卡累加误差，代价是归约通信量翻倍（即"BF16计算、FP32归约"）；
  - `output_dtype`: 每个FSDP包装单元forward输出cast到的精度。

  三个字段均可缺省，取值支持`'bf16'` / `'fp16'` / `'fp32'`（或对应的`torch.dtype`）；缺省字段回落到顶层`mixed_precision`字符串定出的基准精度，完全不配置时行为与旧版本一致。例如：

  ```python
  TransformersModel(
      ...,
      strategy='native_fsdp',
      fsdp_config={'mixed_precision': {'reduce_dtype': 'fp32'}},  # BF16计算、FP32梯度归约
  )
  ```

  注意：该子配置仅对`native_fsdp`生效；启用专家并行（EP）时，因NCCL约束专家组的梯度归约恒在`fp32`下进行。

  约束：生效的`output_dtype`必须与`param_dtype`一致（或缺省），否则构造时抛出`ValueError`——两者不一致会在FSDP单元边界引入dtype转换，梯度检查点重算时张量dtype不一致会导致训练报错；`reduce_dtype`只作用于梯度归约，不受该约束。
- grad_scaler_config: PyTorch的grad_scaler初始化配置，参见：[PyTorch的GradScaler构造](https://github.com/pytorch/pytorch/blob/main/torch/cuda/amp/grad_scaler.py#L25)
- memory_efficient_init: 是否启用FSDP内存高效初始化。启用后仅rank 0加载完整权重，其余rank通过广播获取分片参数，降低初始化阶段的内存和显存峰值。默认`False`。注意：该优化目前仅适用于 transformers <= 4.57.6；对于 transformers >= 5.0.0，可能会导致负面性能影响。
- kwargs:
  - 如果你不希望传递模型config字段，可以把零星的配置从这里放置进去。后续这些参数会传递到`from_pretrained`或者`from_config`中。

TransformersModel支持`@remote_class`注解，并且支持device_mesh，这意味着它可以运行在ray的worker中。

使用样例：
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

## 检查点保存与续训

`TransformersModel.save()` 既可以只保存权重，也可以保存可续训的训练检查点。

- `model.save(name, save_optimizer=True, consumed_train_samples=...)` 保存权重、优化器、调度器、scaler、RNG 状态和 `trainer_state.json`。
- `model.resume_from_checkpoint(checkpoint_dir)` 恢复完整训练状态（权重、优化器、调度器、scaler、RNG），返回 `{'cur_step', 'consumed_train_samples', 'gradient_accumulation_steps'}`，checkpoint 里存了 `component_states` 时一并返回。
- `model.resume_from_checkpoint(checkpoint_dir, resume_only_model=True)` 仅加载权重，不恢复优化器与训练进度：返回的 `cur_step` / `consumed_train_samples` 为 0，`component_states` 为空字典，`gradient_accumulation_steps` 取当前配置。
- `dataloader.resume_from_checkpoint(consumed_train_samples)` 跳过已消费的样本。
- `dataloader.get_state()` 返回 `{'version': 2, 'epoch', 'offset', 'consumed_train_samples', 'data_seed', ...}`，与 checkpoint 一起保存；恢复时 `dataloader.load_state(state)` 精确回到中断位置，旧 checkpoint 只有累计样本数时用 `skip_consumed_samples`。

对于全参训练，恢复模型权重时需要在创建 `TransformersModel` 时直接把 checkpoint 路径传给 `model_id`，例如 `TransformersModel(model_id='./output/fsdp2/last-checkpoint')`，随后再调用 `resume_from_checkpoint(...)` 恢复优化器和训练进度。

如果需要完整的断点续训流程，包括 dataloader 跳过已消费数据的逻辑，建议直接参考 `cookbook/transformers/fsdp2.py`。

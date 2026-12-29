# MegatronModel

这个模型封装了 Megatron 的 LLM，并可以使用 TP/DP/CP/PP/EP 组合启动模型。

> 注意：VPP 的支持目前存在问题，请暂时不要配置使用。

```python
class MegatronModel:

    def __init__(
        self,
        model_id: str,
        config: Optional[PretrainedConfig] = None,
        ddp_config: Optional[Dict[str, Any]] = None,
        device_mesh: Optional[DeviceMesh] = None,
        mixed_precision: Literal['no', 'fp16', 'bf16'] = 'bf16',
        load_weights: bool = True,
        recompute_granularity: Optional[str] = 'full',    # 激活重计算：'full' / 'selective'
        recompute_method: Optional[str] = 'uniform',
        recompute_num_layers: Optional[int] = 1,
        recompute_modules: Optional[list] = None,           # 只重计算的模块列表
        vit_gradient_checkpointing: Optional[bool] = None,
        vit_gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
        new_special_tokens: Optional[List[str]] = None,
        bridge_backend: str = 'mcore-bridge',               # HF 权重到 mcore 的转换后端
        align_grad_reduce: bool = True,
        nccl_comm_warmup: bool = False,
        attn_impl: Optional[str] = None,
        **kwargs,
    ):
        ...

    ...
```

- model_id: 模型 id
- config: 拉起模型的配置
- device_mesh: DeviceMesh 信息
- mixed_precision: 混合精度信息，默认 `bf16`，如果有 30 系以上显卡建议维持不变
- ddp_config: Megatron 的 DDP 配置；其中 `use_distributed_optimizer` 等分布式优化器选项在这里设置
- load_weights: `False` 时不加载预训练权重，只按 config 构造模型（用于从零训练或测试）
- recompute_granularity / recompute_method / recompute_num_layers / recompute_modules: 激活重计算，默认整层 uniform 重计算
- vit_gradient_checkpointing / vit_gradient_checkpointing_kwargs: 单独控制视觉塔的激活重计算，`None` 不改动
- new_special_tokens: 新增特殊 token，构造时扩展词表
- bridge_backend: HF 权重与 mcore 之间的转换后端，`'mcore-bridge'`（默认）或 `'megatron-bridge'`，也可以直接传后端实例；名称未注册时报错
- megatron_adaptor_config: 进程级适配配置。`provider` 可选 `auto`（默认）、`none`、`ma`、`mindspeed`。NPU 自动模式优先使用独立 MegatronAdaptor，缺失时回退到 MindSpeed。请分开安装两者。`none` 跳过自动补丁。使用 MA 时可设置 `gdn_backend="torch"` 选择原生 GDN 回退（卷积、归一化和 Delta Rule）。应在导入 MCore 前初始化，同一进程使用同一配置。在 Ascend 950DT 搭配 fla-core 0.5.2 和 triton-ascend 3.6.0 时，自动模式会为 mcore-bridge 的 GDN 选择 MA 的 PyTorch 实现。 请按 MCore 版本选择配套的 MA。torch 回退兼容 MA core_r0.18.0（query/key/value）和 FLA 风格（q/k/v）两种接口，Q/K 归一化与 FLA 一样在平方和上加 epsilon。
- align_grad_reduce: 默认 `True`，梯度归约按 bucket 对齐并与计算重叠；`False` 时清掉 `grad_sync_func`，退回不对齐的归约
- nccl_comm_warmup: 默认 `False`；开启后对每个 NCCL 通信组做一次 dummy all-reduce，使首个真实 step 不承担建连开销
- attn_impl: 注意力实现，`None` 用 Megatron 默认
- kwargs:
  - 所有 Megatron 初始化的参数，即 [`TransformersConfig`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_config.py#L34) 的配置均可以传递到 kwargs 中。
  - `variable_seq_lengths`：默认 `True`，各 microbatch 的 token 通道按自身长度组织。设为 `False` 要求全部行等长，否则报错；`padding_free=True` 必须保持 `True`（打包后 batch 维为 1，定长切分无法进行）。

MegatronModel 支持 `@remote_class` 注解，并且支持 device_mesh，这意味着它可以运行在 ray 的 worker 中。

使用样例：
```python
from twinkle.model import MegatronModel
from twinkle import DeviceMesh
from twinkle.dataloader import DataLoader
dataloader = DataLoader(...)
model = MegatronModel(model_id='ms://Qwen/Qwen3.5-4B', device_mesh=DeviceMesh.from_sizes(dp_size=2, tp_size=2, pp_size=2), remote_group='actor')
model.add_adapter_to_model(...)
model.set_optimizer('default', adapter_name='...')
for data in dataloader:
  model.forward_backward(...)
  model.clip_grad_and_step(..., gradient_accumulation_steps=16)
```

> 注意：
> 1. megatron 模型不支持使用 AdamW 的原始 optimizer，仅支持配置 `MegatronDistributedOptimizer`，你可以传递 `MegatronDistributedOptimizer`, `default` 来使用它
> 2. megatron 模型不支持使用其他 lr_scheduler，仅支持使用 `OptimizerParamScheduler`，你可以传递 `OptimizerParamScheduler`, `default` 来使用它
> 3. 你需要将 tp/cp/dp/ep/pp/sequence_parallel 配置传入 device_mesh 参数中，以方便 twinkle 管理数据分配。这些参数会由 device_mesh 代为传递到 megatron 初始化流程中

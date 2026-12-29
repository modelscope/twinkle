# MegatronModel

This model wraps Megatron's LLM and can launch the model with any TP/DP/CP/PP/EP combination.

> Note: VPP support currently has problems. Do not configure it for now.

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
        recompute_granularity: Optional[str] = 'full',    # activation recomputation: 'full' / 'selective'
        recompute_method: Optional[str] = 'uniform',
        recompute_num_layers: Optional[int] = 1,
        recompute_modules: Optional[list] = None,           # only the modules in this list are recomputed
        vit_gradient_checkpointing: Optional[bool] = None,
        vit_gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
        new_special_tokens: Optional[List[str]] = None,
        bridge_backend: str = 'mcore-bridge',               # backend for converting HF weights to mcore
        align_grad_reduce: bool = True,
        nccl_comm_warmup: bool = False,
        attn_impl: Optional[str] = None,
        **kwargs,
    ):
        ...

    ...
```

- model_id: the model id
- config: the configuration used to launch the model
- device_mesh: the DeviceMesh
- mixed_precision: the mixed-precision setting, `bf16` by default. With GPUs of the 30 series or newer, keep it unchanged
- ddp_config: Megatron's DDP configuration; distributed-optimizer options such as `use_distributed_optimizer` are set here
- load_weights: when `False`, pretrained weights are not loaded and the model is built from config only (for training from scratch or testing)
- recompute_granularity / recompute_method / recompute_num_layers / recompute_modules: activation recomputation; by default whole layers are recomputed uniformly
- vit_gradient_checkpointing / vit_gradient_checkpointing_kwargs: control activation recomputation of the vision tower separately; `None` leaves it unchanged
- new_special_tokens: new special tokens; the vocabulary is extended at construction time
- bridge_backend: the conversion backend between HF weights and mcore, `'mcore-bridge'` (default) or `'megatron-bridge'`; a backend instance can also be passed directly. An unregistered name raises an error
- megatron_adaptor_config: Megatron process configuration. `provider` accepts `auto` (default), `none`, `ma` or `mindspeed`. On NPU, auto prefers standalone MegatronAdaptor and falls back to MindSpeed. Use separate environments for these packages. `none` skips automatic patching. Use `gdn_backend="torch"` with MA to select the native GDN fallback (convolution, normalization and delta rule). Initialize before importing MCore and keep one configuration per process. On Ascend 950DT with fla-core 0.5.2 and triton-ascend 3.6.0, auto uses MA’s PyTorch GDN kernels for mcore-bridge. Match MA to your MCore version. The torch fallback accepts both MA core_r0.18.0 (query/key/value) and FLA-style (q/k/v) signatures and uses FLA’s additive epsilon for Q/K normalization.
- align_grad_reduce: `True` by default; gradient reduction is aligned per bucket and overlapped with computation. When `False`, `grad_sync_func` is cleared and reduction falls back to the unaligned form
- nccl_comm_warmup: `False` by default. When enabled, one dummy all-reduce is run on each NCCL communication group so that the first real step does not pay the connection setup cost
- attn_impl: the attention implementation; `None` uses the Megatron default
- kwargs:
  - All Megatron initialization arguments, that is, every configuration item of [`TransformersConfig`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_config.py#L34), can be passed through kwargs.
  - `variable_seq_lengths`: `True` by default; the token channel of each microbatch is organized by its own length. Setting it to `False` requires all rows to have the same length, otherwise an error is raised. `padding_free=True` must stay `True` (after packing, the batch dimension is 1, so fixed-length splitting is not possible).

MegatronModel supports the `@remote_class` annotation and device_mesh, which means it can run in a Ray worker.

Example:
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

> Note:
> 1. The Megatron model does not support the original AdamW optimizer; only `MegatronDistributedOptimizer` is supported. You can pass `MegatronDistributedOptimizer` or `default` to use it
> 2. The Megatron model does not support other lr_schedulers; only `OptimizerParamScheduler` is supported. You can pass `OptimizerParamScheduler` or `default` to use it
> 3. You need to pass the tp/cp/dp/ep/pp/sequence_parallel settings into the device_mesh argument so that twinkle can manage data allocation. These settings are passed on by device_mesh to the Megatron initialization flow


# SGLangSampler

`SGLangSampler` 基于 SGLang 引擎，接口与 `vLLMSampler` 对齐：张量并行取自可见设备数，采样按数据并行副本分发，权重经 `CheckpointEngine` 的 NCCL / HCCL 广播到达。

```python
from twinkle.sampler import SGLangSampler

sampler = SGLangSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    engine_args={'enable_lora': True, 'enable_memory_saver': True},
    template='Qwen3_5Template',
)
responses = sampler.sample([traj], sampling_params=SamplingParams(max_tokens=512))
```

## 构造参数

与 `vLLMSampler` 相同：`model_id`、`engine_args`、`device_mesh`、`template`、`template_kwargs`。

- `engine_args` 原样传给 `SGLangEngine`。用户给出的键先按已安装 sglang 的 `ServerArgs` 字段校验，拼写错误或已移除的键直接抛 `RuntimeError`，不会在引擎侧被静默过滤；`tensor_parallel_size`、`data_parallel_size`、`enable_memory_saver` 是 twinkle 自己的键，不在校验范围。
- 未给 `tensor_parallel_size` 时按可见设备数设置；未给 `random_seed` 时按 rank 取 `42 + rank`。
- 引擎在后台事件循环上创建：sglang 把 `tokenizer_manager` 的句柄绑定到创建它的循环，换了循环调用会失效。

## 与 vLLM 的差异

- 权重传输更简单：sglang 的 `update_weights_from_tensor` 自己序列化到 TP worker，没有 ZMQ + CUDA IPC 层，`SGLangEngine` 把收到的张量分桶流式写入。
- `sleep(level)` / `wake_up(tags)` 需要 `engine_args={'enable_memory_saver': True}`，按区域而不是按级别释放；未开启时只打 warning，不做任何事。
- **不支持 LoRA 增量同步**：sglang 从路径注册适配器，不从张量注册，`sync_weights(merge_and_sync=False)` 无法增量推送 LoRA 权重，须用默认的 `sync_weights(merge_and_sync=True)` 发送合并后的基模权重。
- `encode` 需要 `engine_args={'is_embedding': True}` 启动引擎，该标记把模型路由到 sglang 的池化前向。

## 方法

| 方法 | 说明 |
|---|---|
| `sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *, adapter_paths=None, use_base_model=False, token_only=False, session_id=None)` | 与 vLLM 相同的语义。`adapter_paths` 逐输入的 LoRA 由 sglang 按请求携带（`lora_path`），一个运行批次最多容纳 `max_loras_per_batch` 个适配器 |
| `encode(...)` | 池化前向 |
| `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)` | 产出 `(delta_text, finish_reason)` |
| `sleep(level=1)` / `wake_up(tags=None)` | 需要 `enable_memory_saver=True` |
| `reset_prefix_cache()` | 清前缀缓存 |
| `receive_weights(...)` | 接收广播权重并流式写入引擎 |
| `apply_patch(patch_cls, **kwargs)` | 给引擎打补丁 |


# vLLMSampler

`vLLMSampler` 基于 vLLM 的 AsyncLLM 引擎，是标准的采样后端。

```python
import twinkle
from twinkle import DeviceMesh
from twinkle.data_format import SamplingParams, Trajectory
from twinkle.sampler import vLLMSampler

twinkle.initialize(mode='local', nproc_per_node=1)

sampler = vLLMSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    engine_args={'enable_lora': True, 'max_lora_rank': 16},
    device_mesh=DeviceMesh.from_sizes(dp_size=1),
    template='Qwen3_5Template',            # 实例、类或注册名；也可之后 set_template
)

responses = sampler.sample(
    [Trajectory(messages=[{'role': 'user', 'content': 'What is 2 + 3?'}])],
    sampling_params=SamplingParams(max_tokens=512, temperature=0.7, top_p=0.9, num_samples=4),
    adapter_path='path/to/lora',           # 已保存的 LoRA，rank 不超过 max_lora_rank
)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `model_id` | HuggingFace / ModelScope 模型 ID 或本地路径 |
| `engine_args` | 传给 `VLLMEngine`，即 vLLM 的 `AsyncLLM` 参数。未给 `tensor_parallel_size` 时按可见设备数设置；未给 `seed` 时按 rank 取 `42 + rank` |
| `device_mesh` | 数据并行布局，每个副本一个引擎 |
| `template` / `template_kwargs` | 编码 `messages` 输入的模板，在每个副本上构建 |

构造时把 `VLLM_WORKER_MULTIPROC_METHOD` 设为 `spawn`，并在后台事件循环中创建引擎（vLLM 的异步方法必须在创建引擎的循环里调用）。引擎建好后通过 `collective_rpc('monkey_patch_model')` 给各 worker 打补丁，并应用 `VLLMLoraWeights` 补丁。`shutdown` 注册到 `atexit`。

## 方法

### sample

```python
sampler.sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *,
               return_encoded=False, use_base_model=False, adapter_paths=None,
               token_only=False, session_id=None) -> List[SampleResponse]
```

- `inputs` 带 `messages` 时需要模板编码，带 `input_ids` 时直接送引擎；编码后的多模态输入保留 `engine_input_ids` 与原始媒体。
- `adapter_paths`：逐输入的 LoRA 路径。vLLM 常驻最多 `max_loras` 个适配器并可在同一运行批次中混用，多租户服务不必按适配器串行；需要引擎以 `enable_lora=True` 构建，与 `adapter_path` 互斥。
- `token_only`：只返回 token ID 与 logprobs，不做模板处理与训练特征组装，输入须已带 `input_ids`。
- `session_id`：路由键，同一多轮 episode 的调用落到同一副本。

返回与输入等长的 `SampleResponse`，每个含 `num_samples` 个 `SampledSequence`。`sampling_params.max_tokens=0` 只对 prompt 打分。

### encode

`encode(inputs, pooling_params=None, adapter_name='', adapter_path=None, *, adapter_paths=None) -> List[PoolingResponse]`：池化前向，按 `pooling_params` 指定的头输出 embedding 或分类分数；路由、编码与 LoRA 解析与 `sample` 相同，引擎须以 `engine_args={'runner': 'pooling'}` 构建，否则 vLLM 没有池化头可运行。

### 流式

- `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)`：生成器，逐步产出 `(delta_text, finish_reason)`，内部用模板 `encode_prompt` 编码并把媒体一起送引擎。
- `sample_stream_to_queue(queue, inputs, ...)`：把流式增量推到跨进程的 Ray 队列。

### 显存与缓存

- `sleep(level=1)`：colocate 模式下释放引擎显存；`wake_up(tags=None)` 恢复权重 / KV 缓存，调用返回时引擎已就绪。
- `reset_prefix_cache()` / `reset_mm_cache()` / `reset_encoder_cache()`：清前缀缓存、多模态缓存、编码器缓存。

### 权重同步

权重由 `CheckpointEngine` 经 NCCL / HCCL 广播，`receive_weights(...)` 把到达的张量分桶流式写进 vLLM worker，不在 GPU 上累积整份权重副本；LoRA 增量经 worker extension 的 ZMQ + CUDA IPC 通道传输。见 [CheckpointEngine](../检查点引擎/CheckpointEngine.md)。

### 其他

- `get_spec_decode_metrics(reset=True)`：各副本自上次调用以来的投机解码草稿 / 接受计数。
- `unload_adapter_paths(adapter_paths)`：卸载已加载的 LoRA。`load_full_weights_from_path(path)`：从磁盘读整模 HF checkpoint 并流式写进引擎基模，不经训练模型；全参训练的 checkpoint 目录没有 `adapter_config.json`，同样走这条路径替换基模权重。`path` 不传用 `model_id`；返回 0 表示该路径已加载，1 表示重新加载。

## 远程执行

```python
import twinkle
from twinkle import DeviceGroup, DeviceMesh
from twinkle.sampler import vLLMSampler

twinkle.initialize('ray', groups=[DeviceGroup(name='sampler', ranks=4, device_type='cuda')])

sampler = vLLMSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    device_mesh=DeviceMesh.from_sizes(dp_size=4),
    remote_group='sampler',
)
```

`sample`、`sleep`、`wake_up` 等在 `@remote_class` / `@remote_function` 下按声明的副本数分发，调用方只拿到返回值，见 [RemoteClass](../训练中间件/RemoteClass.md)。

## 环境变量

| 变量 | 含义 |
|---|---|
| `TWINKLE_VLLM_IPC_TIMEOUT_S` | 与 vLLM worker extension 之间 IPC 通道（ZMQ REQ/REP）的超时秒数，默认 300，须大于 0 |

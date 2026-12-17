
# TransformersSampler

`TransformersSampler` 用 `AutoModelForCausalLM.generate()` 采样，不依赖推理引擎。两种模式：

- 加载一个模型采样（传 `model_id`）。
- 作为已有 `TransformersModel` 的采样视图（传 `model`）：生成由该模型的 worker 完成，用它们已持有的权重，不复制第二份模型，也不做权重同步。训练过程中在 driver 上这样构造（不传 `remote_group`，它自己不持有权重），即可直接用当前策略采样。

```python
from twinkle.sampler import TransformersSampler

sampler = TransformersSampler(model_id='Qwen/Qwen3.5-4B', template='Qwen3_5Template')
responses = sampler.sample([traj], sampling_params={'max_tokens': 256})

# 训练中：复用训练模型的 worker
sampler = TransformersSampler(model=training_model, template=template)
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `model_id` | 模型 ID 或本地路径；与 `model` 二选一，都不传或都传报错 |
| `model` | 一个 `TransformersModel`，采样交给它的 worker |
| `engine_args` | 传给 `TransformersEngine`：`dtype`、`device_map`、`max_model_len`、`attn_implementation`、`trust_remote_code` 及 `from_pretrained` 接受的其他参数；`max_batch_size`（默认 8）是每次 `generate()` 合并的 prompt 数，越大越快，直到长短 prompt 的 padding 浪费与激活显存抵消收益。传 `model` 时忽略 |
| `device_mesh` | 数据并行布局。传 `model` 时忽略，切分由模型自己负责 |
| `template` / `template_kwargs` | 编码 `messages` 输入的模板；`model` 模式下交给模型，在模型侧编码 |

## sample

```python
sample(inputs, sampling_params=None, adapter_name='', adapter_path=None, *,
       return_encoded=False, use_base_model=False, adapter_paths=None, strict=True, session_id=None)
```

- `inputs` 可以是带 `input_ids` 的 `InputFeature`，或带 `messages` 的 `Trajectory`（须构造时传 `template`）。
- `max_tokens == 0` 与 vLLM 后端一致：生成一个 token 后丢弃，只为 prompt 取得 logprobs。
- `adapter_paths`：为与 `vLLMSampler` 对齐而接受，但 peft 一次只能激活一个适配器，因此按适配器分组、各自成批；正确但随适配器数量变慢，与 `adapter_path` 互斥。
- `strict=False`：单条输入编码或生成失败返回空 `SampleResponse`（`stop_reason='error'`），不中止整批，结果列表仍与 `inputs` 对齐。
- `model` 模式下批次小于模型的 DP 宽度时，重复最后一个输入补齐再裁回，避免空分片让集合通信挂起。

## 其他方法

- `sample_stream(inputs, sampling_params=None, adapter_name='', adapter_path=None)`：产出 `(delta_text, finish_reason)`。
- `sleep(level=1)` / `wake_up(tags=None)`：释放与恢复引擎显存；`model` 模式下没有自己的引擎，调用抛 `RuntimeError`，应改调模型上的对应方法。
- `add_adapter_to_sampler` 抛 `NotImplementedError`：该后端只从磁盘加载适配器，用 `adapter_path` 传给 `sample`。
- `get_state_keys()`：引擎保存的状态键。


# Sampler

`Sampler` 对一条或多条轨迹生成补全，是 rollout 的采样组件。基类定义统一接口，三个后端实现只在引擎与权重同步方式上不同：

| 类 | 引擎 | 适用 |
|---|---|---|
| `vLLMSampler` | vLLM AsyncLLM | 标准选择，PagedAttention 与连续批处理，支持 LoRA 混批 |
| `SGLangSampler` | SGLang Engine | 与 vLLM 同等的吞吐，权重同步更简单；不支持 LoRA 增量同步 |
| `TransformersSampler` | `AutoModelForCausalLM.generate` | 无推理引擎依赖的环境；可作为训练中 `TransformersModel` 的采样视图，不复制权重 |

ms-swift 中由 `--rollout_sampler vllm|sglang` 选择；`TransformersSampler` 用于没有 vLLM / SGLang 的部署与测试。

服务端由配置里的 `sampler_type` 选择：`vllm` / `vllm_async`、`sglang` / `sglang_async`、`torch`（构造 `TransformersSampler`），`mock` 用于测试。{ref}`客户端流式 GRPO 示例 <client-async-grpo>` 使用 `vllm`，采样和训练由客户端的 `StreamingDriver` 调度。

## 基类接口

```python
from twinkle.sampler import Sampler

class Sampler:
    def sample(self, inputs, sampling_params=None, adapter_name='', *, num_samples=1) -> List[SampleResponse]: ...
    def encode(self, inputs, pooling_params=None, adapter_name='') -> List[PoolingResponse]: ...
    def set_template(self, template_cls, **kwargs): ...
    def apply_patch(self, patch_cls, **kwargs): ...
    def close(self): ...
```

- `inputs`：`Trajectory` 或其列表。带 `messages` 的轨迹由 `template` 编码，带 `input_ids` 的轨迹直接送引擎。
- `sampling_params`：`SamplingParams` 或同形字典，`num_samples` 决定每个 prompt 的生成数；返回的 `SampleResponse` 与输入一一对应，每个含 `num_samples` 个 `SampledSequence`（见 [Sampling](../数据格式/Sampling.md)）。
- `encode`：池化前向，输出 embedding、分类分数或相关性分数；只有 vLLM、SGLang 实现覆盖，其他后端抛 `NotImplementedError`。
- `set_template(template, **kwargs)`：替换全部副本上的模板，`template` 可以是实例、类或注册名。
- `apply_patch(patch_cls, **kwargs)`：给引擎打补丁，见 [Patch](../补丁/Patch.md)。
- `close()`：先调子类的 `shutdown` 关闭引擎，再释放持有的副本。

三个后端的构造函数签名一致：`(model_id, engine_args=None, device_mesh=None, template=None, template_kwargs=None)`。`device_mesh` 描述数据并行的副本布局；`engine_args` 原样传给引擎，未给 `tensor_parallel_size` 时按可见设备数自动设置，未给随机种子时按 rank 取 `42 + rank`，使各副本采样结果不同。

## sample 的通用关键字参数

三个实现都在 `sample` 上接受：

| 参数 | 含义 |
|---|---|
| `adapter_name` / `adapter_path` | 本次调用统一使用的 LoRA 名与路径 |
| `adapter_paths` | 逐输入的 LoRA 路径列表，`None` 表示用基模；与 `adapter_path` 互斥 |
| `use_base_model` | 忽略已加载的 LoRA |
| `session_id` | 路由键：相同 `session_id` 的调用落到同一副本，多轮 episode 的前缀缓存留在原地 |
| `token_only`（vLLM / SGLang） | 只返回 token 与 logprobs，不做模板处理；输入须已带 `input_ids` |
| `return_encoded`（vLLM / Transformers） | 在响应中返回编码后的 `InputFeature` |
| `strict`（Transformers） | `False` 时单条输入编码或生成失败返回空结果，不抛错 |

`max_tokens=0` 只对 prompt 打分，不追加 assistant 消息。

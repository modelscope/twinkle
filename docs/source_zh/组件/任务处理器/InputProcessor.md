# InputProcessor

InputProcessor 承载了不同任务的数据准备过程。

```python
class InputProcessor:

    def __init__(self, device_mesh: Optional[DeviceMesh] = None,
                 padding_free: bool = False,
                 framework: Literal['transformers', 'megatron'] = 'transformers',
                 seq_align_to: Optional[int] = None,
                 **kwargs):
        ...

    def __call__(self, inputs: Union[InputFeature, List[InputFeature]], **kwargs) -> Union[InputFeature, List[InputFeature]]:
        # 整体处理的入口
        ...

    def prepare_inputs(self, inputs: Union[List[InputFeature], InputFeature], **kwargs) -> List[InputFeature]:
        # 移动到 cuda 设备上
        ...

    def pad_cp(self, inputs: List[InputFeature], **kwargs) ->List[InputFeature]:
        # 处理 cp
        ...

    def split_cp(self, inputs: List[Dict[str, Any]], **kwargs) -> List[Dict[str, Any]]:
        # 处理 cp
        ...

    def collate_fn(self, inputs: List[InputFeature], micro_batch_size: Optional[int] = None,
                   variable_seq_lengths=False, micro_batch_plan: Optional[List[List[int]]] = None,
                   **kwargs) -> List[InputFeature]:
        # data_collator
        ...
```

- device_mesh: 用于切分 cp。如果没有 cp，device_mesh 参数可以不传。
- padding_free: 是否将多个样本拼接为一个，这个功能和 PackingDataset 比较相似，但 PackingDataset 会让每个 batch 长度基本一致，而 padding_free 仅考虑本 batch 内部的拼接。
  - 使用 PackingDataset 会自动在 InputProcessor 内触发 padding_free
- framework: 支持 transformers 和 megatron。不同的模型架构返回的模型输入略有不同
- seq_align_to: 每条序列的 token 数必须达到的 kernel 对齐倍数（Megatron fp8/fp4 GEMM：delayed/tensorwise 16、mxfp8 32、blockwise 128），`None` 或 1 关闭；`pad_cp` 会把它与 CP / SP 的对齐要求合并
- collate_fn 的 `micro_batch_plan`：Megatron 动态批处理给出的 token 预算分组，每组按自己的行数与最长长度独立 collate

> Twinkle 将 collate_fn 放入 InputProcessor 中，因为不同的任务（sft/grpo 等）对输入需求是不同的。目前 InputProcessor 默认执行在模型端，因为这样可以将 DataLoader 和模型进行解耦。
> 因为 collate_fn 和运行任务、Megatron 的 micro_batch_size 等信息有关，如果在 DataLoader 中运行，会导致 DataLoader 无法独立成为组件，其逻辑也会变得复杂。

两侧的接受范围不同：

- `DataLoader.set_processor` 把传入对象直接当作 torch DataLoader 的 `collate_fn`，因此普通函数可用。
- `model.set_processor` 虽然也原样接受函数（`construct_class` 对非类非字符串的输入直接返回），但 forward 前有 `assert isinstance(processor, InputProcessor)`，函数会在前向时失败。模型侧的自定义逻辑要继承 `InputProcessor`。

```python
# DataLoader 侧：普通函数即可
def my_collate(inputs: List[InputFeature]) -> List[InputFeature]:
    return ...

dataloader.set_processor(my_collate)

# 模型侧：继承基类
class MyProcessor(InputProcessor):
    def collate_fn(self, inputs, micro_batch_size=None, variable_seq_lengths=False, **kwargs):
        return ...

model.set_processor(MyProcessor, padding_free=True)
```

## 任务类型

模型的前向任务由 `task_type` 决定，`twinkle.processor.tasks.TASKS` 给出每个任务在 processor 侧的数据契约，InputProcessor 据此决定 forward 之后做哪种归约：

| task_type | 前向输出 | forward 后的归约 | 可拆 micro-batch |
|---|---|---|---|
| `causal_lm` | 全词表 log-softmax logps | 无 | 是 |
| `value` | 每个 token 的分数 `[B, T]` | 无，标签按 token 对齐 | 是 |
| `seq_cls` / `reranker` | 每个 token 的分数 `[B, T, num_labels]` | `_postprocess_seq_cls`：取每条序列最后一个有效 token 的分数，得到 `[n_seqs, num_labels]` | 是 |
| `embedding` | 每个 token 的特征 `[B, T, H]` | `_postprocess_embedding`：最后一个有效 token 处的池化，得到 `[n_seqs, H]` | 否 |
| `generative_reranker` | 每个 token 的 yes 减 no 分数 `[B, T, 1]` | `_postprocess_generative_reranker`：取最后一个有效 token，得到 `[n_seqs, 1]` | 是 |
| `decision` | 按记录组织的分数 | 由读出头自行完成 | 否 |

归约方法对 packing 与序列并行感知：最后一个有效 token 的位置在未 padding 的全局坐标系中计算，再经与 `input_ids` 相同的 pad + split 对齐到各 rank。`embedding` 与 `decision` 的标签或编码在 forward 内部产生，一个 dataloader 单元必须整体进入 forward，不能按样本拆分。

读出头本身由模型层决定：`value`，`seq_cls`，`reranker` 既可以走模型家族自带的头（HF 的 `*ForSequenceClassification`，mcore-bridge 的 `task_type`），也可以走附着式头（`twinkle.module.head.SeqClsHead`，多 LoRA 宿主上每个 adapter 槽位一份），forward 时按模型是否带附着头选择。`generative_reranker` 不建头，分数来自 yes / no 两个 token 的 logit 差。

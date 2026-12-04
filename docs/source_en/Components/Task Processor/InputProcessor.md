# InputProcessor

InputProcessor holds the data preparation for different tasks.

```python
class InputProcessor:

    def __init__(self, device_mesh: Optional[DeviceMesh] = None,
                 padding_free: bool = False,
                 framework: Literal['transformers', 'megatron'] = 'transformers',
                 seq_align_to: Optional[int] = None,
                 **kwargs):
        ...

    def __call__(self, inputs: Union[InputFeature, List[InputFeature]], **kwargs) -> Union[InputFeature, List[InputFeature]]:
        # Entry point for whole-batch processing
        ...

    def prepare_inputs(self, inputs: Union[List[InputFeature], InputFeature], **kwargs) -> List[InputFeature]:
        # Move to the cuda device
        ...

    def pad_cp(self, inputs: List[InputFeature], **kwargs) ->List[InputFeature]:
        # Handle CP
        ...

    def split_cp(self, inputs: List[Dict[str, Any]], **kwargs) -> List[Dict[str, Any]]:
        # Handle CP
        ...

    def collate_fn(self, inputs: List[InputFeature], micro_batch_size: Optional[int] = None,
                   variable_seq_lengths=False, micro_batch_plan: Optional[List[List[int]]] = None,
                   **kwargs) -> List[InputFeature]:
        # data_collator
        ...
```

- device_mesh: used to split CP. If there is no CP, the device_mesh argument can be omitted.
- padding_free: whether to concatenate multiple samples into one. This is similar to PackingDataset, but PackingDataset keeps the length of every batch roughly the same, while padding_free only concatenates within the current batch.
  - Using PackingDataset automatically triggers padding_free inside InputProcessor
- framework: supports transformers and megatron. The returned model inputs differ slightly between the two
- seq_align_to: the kernel alignment multiple that each sequence's token count must reach (Megatron fp8/fp4 GEMM: 16 for delayed/tensorwise, 32 for mxfp8, 128 for blockwise); `None` or 1 turns it off. `pad_cp` merges it with the alignment requirements of CP / SP
- collate_fn's `micro_batch_plan`: the token-budget grouping given by Megatron dynamic batching; each group is collated independently with its own row count and maximum length

> Twinkle puts collate_fn into InputProcessor because different tasks (sft/grpo, etc.) need different inputs. Currently InputProcessor runs on the model side by default, because this decouples the DataLoader from the model.
> Because collate_fn depends on the running task, Megatron's micro_batch_size, and other such information, running it in the DataLoader would keep the DataLoader from being an independent component and would complicate its logic.

The two sides accept different kinds of input:

- `DataLoader.set_processor` passes the given object directly as the torch DataLoader's `collate_fn`, so a plain function works.
- `model.set_processor` also accepts a function as is (`construct_class` returns input that is neither a class nor a string directly), but before forward there is `assert isinstance(processor, InputProcessor)`, so a function fails at forward time. Custom logic on the model side must inherit from `InputProcessor`.

```python
# DataLoader side: a plain function is enough
def my_collate(inputs: List[InputFeature]) -> List[InputFeature]:
    return ...

dataloader.set_processor(my_collate)

# Model side: inherit from the base class
class MyProcessor(InputProcessor):
    def collate_fn(self, inputs, micro_batch_size=None, variable_seq_lengths=False, **kwargs):
        return ...

model.set_processor(MyProcessor, padding_free=True)
```

## Task Types

The model's forward task is decided by `task_type`. `twinkle.processor.tasks.TASKS` gives the data contract of each task on the processor side, and InputProcessor uses it to decide which reduction to apply after forward:

| task_type | Forward output | Post-forward reduction | Can split into micro-batches |
|---|---|---|---|
| `causal_lm` | Log-softmax logps over the full vocabulary | None | Yes |
| `value` | Per-token scores `[B, T]` | None; labels are aligned per token | Yes |
| `seq_cls` / `reranker` | Per-token scores `[B, T, num_labels]` | `_postprocess_seq_cls`: takes the score of the last valid token of each sequence, yielding `[n_seqs, num_labels]` | Yes |
| `embedding` | Per-token features `[B, T, H]` | `_postprocess_embedding`: pooling at the last valid token, yielding `[n_seqs, H]` | No |
| `generative_reranker` | Per-token yes-minus-no score `[B, T, 1]` | `_postprocess_generative_reranker`: takes the last valid token, yielding `[n_seqs, 1]` | Yes |
| `decision` | Scores organized by record | Done by the readout head itself | No |

The reduction methods are aware of packing and sequence parallelism: the position of the last valid token is computed in the unpadded global coordinate system, then aligned to each rank through the same pad + split that `input_ids` go through. The labels or encodings of `embedding` and `decision` are produced inside forward, so one dataloader unit must enter forward as a whole and cannot be split per sample.

The readout head itself is decided at the model layer: `value`, `seq_cls`, and `reranker` can use the head that comes with the model family (HF's `*ForSequenceClassification`, mcore-bridge's `task_type`) or an attached head (`twinkle.module.head.SeqClsHead`, one per adapter slot on a multi-LoRA host); at forward time the choice follows whether the model carries an attached head. `generative_reranker` builds no head; its score comes from the logit difference between the yes / no tokens.

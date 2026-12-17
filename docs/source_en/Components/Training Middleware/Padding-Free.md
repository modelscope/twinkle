# Padding-Free training

Padding-free (packing) concatenates several sequences into one row before feeding them to the model, marking sequence boundaries with `position_ids` (each sequence restarts counting from 0), so that no wasted computation is done on padding tokens.

```text
Padding:       [tok tok tok PAD PAD PAD]  [tok tok PAD PAD PAD PAD]
Packing:       [tok tok tok tok tok ...]   ← several sequences in one row, no padding
```

## Two ways to enable it

Model side: turn on `padding_free` of the `InputProcessor`, which only concatenates the samples within the current batch.

```python
from twinkle.processor import InputProcessor

model.set_processor(InputProcessor, padding_free=True)
```

Dataset side: use `PackingDataset` / `IterablePackingDataset` to bin by `max_length`, so that the batches have similar lengths.

```python
from twinkle.dataset import PackingDataset, DatasetMeta

dataset = PackingDataset(DatasetMeta(...), packing_num_proc=8)
dataset.set_template('Qwen3_5Template', max_length=2048)   # the binning target length is taken from template.max_length
dataset.map(...)
dataset.encode()
dataset.pack_dataset()
```

Binning happens after `encode` and writes `position_ids`. When `InputProcessor` detects that `position_ids` within a row return to zero more than once (`_is_packed_position_ids`), it treats it as a packed batch, so dataset-side binning does not need `padding_free` turned on explicitly.

Under the Megatron backend, `padding_free=True` requires `variable_seq_lengths=True`, otherwise `set_processor` raises `ValueError`: after packing the batch dimension is 1, and fixed-length micro-batch splitting cannot proceed.

## How boundary information reaches the kernel

`InputProcessor` derives the cumulative sequence lengths from the positions of 0 in `position_ids` (`_get_packed_seq_params`):

- transformers + GatedDeltaNet: writes `cu_seq_lens_q`, `cu_seq_lens_k`, `max_length_q`, `max_length_k`
- megatron: writes `packed_seq_params` (`qkv_format='thd'`)

When sequence parallel, context parallel, or fp8/fp4 alignment (`seq_align_to`) needs the length padded, pad by segment or by the whole row; the padded tokens carry `labels=-100` and `loss_scale=0` and do not take part in the loss. Padding happens before `cu_seqlens` is derived, so the packed parameters describe the padded layout.

## Attention backend requirements

Packed rows must use a FlashAttention-family backend (`attn_implementation` name contains `flash_attention` or `flash_attn`, e.g. `flash_attention_2`, `flash_attention_3`). Sequence boundaries reach FA's varlen kernel only through `cu_seqlens`; twinkle does not build a block-diagonal 4D mask for packed rows in transformers, so SDPA / eager still get the causal mask of the whole row, the concatenated sequences attend to each other, and the result is wrong.

| Attention backend | Packed batch |
|-----------|---------|
| `flash_attention_2` / `flash_attention_3` | Supported |
| `sdpa` | Not supported |
| `eager` | Not supported |

Explicit guards in the code:

- GatedDeltaNet models (sequence parallel not enabled): non-FA backends raise `RuntimeError` directly
- Sequence parallel + packed input: FA2/3 is required, otherwise `NotImplementedError`; the SDPA backend raises `RuntimeError` directly when it sees `padding_free`

## GatedDeltaNet patch (Qwen3.5 / Qwen4Exp)

Qwen3.5 is a hybrid architecture of standard attention and GatedDeltaNet linear attention. The native torch GatedDeltaNet does not reset the linear-attention state at packing boundaries, so the state of the previous sequence leaks into the next one.

`GatedDeltaNetPaddingFreePatch` (`twinkle.patch.gdn_padding_free`) identifies its target by the per-layer `linear_attn` type rather than the model name, and supports `Qwen3_5GatedDeltaNet`, `Qwen3_5MoeGatedDeltaNet`, and `Qwen4ExpTextGatedDeltaNet`. It is applied automatically by `_ensure_gdn_padding_free_patch` before the model is wrapped, and skipped when sequence parallel is enabled.

The patch does two things:

1. Replaces the decoder layer's `forward`: when the layer's `layer_type == 'linear_attention'` and the input carries `cu_seq_lens_q`, it passes that into `linear_attn`; other layers take the original path
2. Replaces GatedDeltaNet's `forward`: for the duration of the call it swaps `causal_conv1d_fn` and `chunk_gated_delta_rule` for flash-linear-attention kernel wrappers that take `cu_seqlens`, and restores them in `finally`; at the same time it strips `cu_seq_lens_*` / `max_length_*` so that FA metadata does not leak into FLA

`Qwen4ExpTextGatedDeltaNet` natively forwards the varlen arguments, so only GatedDeltaNet itself is patched and the decoder layer is left alone.

### Requirements

- `flash-linear-attention` must be installed; when missing, `NotImplementedError` is raised (suggesting installing the package or turning off padding_free/packing)
- On NPU, `npu_causal_conv1d_fn` from `twinkle.kernel.ops.fla.npu` is used instead (takes effect when the module carries the `_twinkle_npu_patched` marker)
- When sequence parallel is enabled, `Qwen3_5GatedDeltaNetUlyssesPatch` takes over; packed Qwen3.5 sequence parallel needs FLA or a supported native GDN kernel, otherwise `NotImplementedError` is raised

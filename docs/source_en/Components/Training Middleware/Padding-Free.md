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

## Training With a Shared Prefix

With the Transformers backend and a compatible SDPA decoder, pass `share_prefix=True` to reuse a common prefix within each rank's micro-batch.

```python
model.forward_backward(inputs=batch, micro_batch_size=2, share_prefix=True)
model.clip_grad_and_step()
```

The prefix is evaluated once. A causal mask lets each suffix attend to the prefix and to its own earlier tokens. For losses that only need token log probabilities, Twinkle normalizes each packed vocabulary row once and gathers each branch's labels from it. The resulting token scores keep their original batch layout, and the backward pass adds the contributions of all branches at the shared position. Modes that need full logits or specialized scoring still use the original batch layout for logits.

The full-attention implementation covers Llama, Qwen2 and Qwen3 text decoders and can preserve Qwen2.5-VL media inputs when the common prefix consists of text before the media. Each rank uses its local inputs in data-parallel training. Dense Qwen3.5 text inputs have a separate GatedDeltaNet execution path for single-device FP32 with the Torch GDN implementation. It aligns the prefix to a recurrence chunk and gives each branch the same differentiable convolution history and recurrent state. Eligible tokens must have identical IDs and position encodings. Twinkle uses the ordinary forward for incompatible inputs, models or kernels, and when the dense attention mask exceeds its size or attention-work limits.

For a benchmark, keep sample order, micro-batch sizes, optimizer settings and weights fixed. Report end-to-end step time and peak allocated memory from both paths. Savings in processed tokens and wall-clock speedup are separate measurements because both paths may use different SDPA kernels.

For Llama, Qwen2 and Qwen3, if a single trunk fails the attention budget, Twinkle also tries adjacent groups within that micro-batch. For example, with four samples ordered A1, A2, B1, B2, two long shared prompts can produce two independent SDPA rows. Adjacent rows join when their shared prefix makes a packed pair no more expensive in attention scores than the original pair. The shortest adjacent match sets the group prefix. After padding to equal widths, the total mask must fit both the original attention budget and 64 Mi elements. DP dispatch and micro-batch splitting do not reorder samples. This path excludes SP/CP and nested branches.

For cross-entropy and log-probability-only GRPO, all supported shared paths project the union of supervised columns across packed rows. Ignored positions return zero in this mode. Request `output_fields=('logps',)` for scores at all positions. This disables projection, as does falling back to ordinary training.

### Experimental Ascend BF16 path

Use `share_prefix=True` with `mixed_precision='bf16'`, `attn_implementation='flash_attention_2'` and right-padded text rows (`padding_free=False`). Dense Qwen3.5 requires FLA. Llama, Qwen2 and Qwen3 use only full attention. Each physical row contains all trunks followed by nonempty suffixes. One TND call per full attention layer gathers post-RoPE K/V using separate Q and K boundaries and a fixed 2048 × 2048 right-down causal template. GDN prepends the parent convolution history and gathers differentiable final states for the suffix call. The forward checks that all expected layers consumed the layout. No SP/CP, vision inputs, nested trees or sliding windows on this path.

Provide adjacent encoded samples. DP keeps the original rank slices to preserve per-rank loss weighting. Within each rank, micro-batching prefers cuts between samples with shorter common prefixes when the budget permits. Larger groups can split, each with its own trunk. No sample shuffle is performed. Dynamic planning conservatively budgets the original padded rows so a fallback fits. Dynamic prefix planning uses contiguous batches instead of FFD/KK. Use the ordinary path for prepacked data.

Run `bash cookbook/transformers/check_prefix_npu.sh` for operator, mixed-layer and CPU tests. Append a local Qwen3.5-4B path to also run plain, padding-free and shared SFT and fixed-trajectory GRPO in separate processes. Set `NPROC_PER_NODE=2` for the two-rank FSDP2 benchmark. Compare per-rank losses and peak allocations and use the slowest rank per step. The reported hit rate counts micro-batches. The synthetic benchmark excludes rollout.

The default per-rank batch has four synthetic rows with a 2048-token prompt and a 512-token response. SFT uses one prompt and GRPO uses two. The runner compares the first backward pass before any optimizer update. GRPO uses the plain run's detached response scores as the old policy for all modes. Add `--ablation` to include `shared_full`, which keeps sharing and requests full log probabilities to disable supervised-only projection. The reported compression ratio divides logical input tokens by tokens entering the decoder.

Check `prefix-results.*/reports/summary.txt` for errors and timing. A finished run still needs numerical review. The report archive excludes the local reference tensors. To retry incomplete cases, keep the run directory and repeat the same command with `--resume prefix-results.<id>`. Use a new run when changing code, devices, model weights or settings.

Losses that use the fused LM head keep their existing execution path.

From the Twinkle repository root, run `bash cookbook/transformers/shared_prefix.sh` to compare the two modes on synthetic inputs with a public model. To exercise the GDN path on an Ascend host, pass `--device npu --model-id /path/to/Qwen3.5-4B`. The example checks the actual packed input shape before the optimizer step.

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

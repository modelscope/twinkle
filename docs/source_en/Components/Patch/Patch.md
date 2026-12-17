# Patch

Patch applies patches to a model or engine: changing the shape of the training task (for example, turning a causal LM into a sentence-embedding model), working around defects in upstream code, or adapting to specific hardware. Most training does not need it; the model already installs the necessary patches for the task automatically.

## Interface

```python
class Patch:

    def __call__(self, module, *args, **kwargs):
        ...                       # apply the patch; module can be an nn.Module or a list of them

    def unpatch(self, module, *args, **kwargs):
        ...                       # undo; the base class raises NotImplementedError
```

Two ways to use it:

```python
model.apply_patch(SomePatch, **kwargs)        # remote call, applied on the model side

from twinkle.patch import apply_patch, apply_context
apply_patch(module, SomePatch, **kwargs)      # apply the patch to a local module directly
with apply_context(module, SomePatch):        # patch on entry, unpatch on exit (also undone on exception)
    ...
```

`apply_context` requires the patch to implement `unpatch`. Patches can also be loaded from the Hub or a local path:

```python
model.apply_patch('ms://twinkle-kit/qwen3_moe_transformers4_patch')
apply_patch(module, '/path/to/patch_dir')
```

> Resolution by name looks in the `twinkle.patch` namespace, which only exports `apply_patch` / `apply_context` / `Patch`; the concrete patch classes live in the submodules, so pass the class itself (`from twinkle.patch.transformers_emb import TransformersEmbeddingPatch`) or a plugin id, not just the class name as a string.

## Built-in patches

| Patch | Effect |
|---|---|
| `TransformersEmbeddingPatch` / `MegatronEmbeddingPatch` | Turns a causal LM into a sentence-embedding feature extractor; can be `unpatch`ed |
| `MegatronHiddenPassthroughPatch` | Replaces the `output_layer` of the last PP chunk with identity to expose hidden states |
| `TransformersValuePatch` | Makes the seq_cls head output per-token scores (skipping HF's internal pooling), for the PPO critic |
| `TransformersGenerativeRerankerPatch` | Wraps `lm_head` to output per-token relevance scores `[B, T, 1]` |
| `TransformersFusedCEPatch` | Skips the `lm_head` matmul and hands over to the fused linear CE loss |
| `GatedDeltaNetPaddingFreePatch` | Padding-free adaptation for GatedDeltaNet |
| `Qwen3VLDeepstackSPPatch` | Makes `_deepstack_process` of Qwen3-VL support sequence parallel |
| `NoSplitModulesPatch` | Sets `_no_split_modules` so FSDP2 splits at layer boundaries |
| `DeepSpeedLeafModulesPatch` | Marks MoE blocks as ZeRO-3 leaf modules |
| `DeepSpeedParamWrapperPatch` / `DeepSpeedModulesToSavePatch` | Compatibility fixes for `ParamWrapper.get_param` / `ModulesToSaveWrapper.__setattr__` under ZeRO-3 |
| `DeepSpeedHookReorderPatch` | Reorders forward pre-hooks after `deepspeed.initialize` |
| `MegatronBatchedP2PGroupPatch` | Puts `_batched_p2p_ops` on the WORLD group to avoid PP hangs from subgroup P2P |
| `MegatronPeft` | Adapts peft to Megatron: skips `_check_merge_allowed` and decides tied modules by `share_embeddings_and_output_weights` (Megatron's `TransformerConfig` has no `.get()`); applied only once per process |
| `TorchDCPParallelReaderPatch` | Parallel + progress-bar DCP `read_data` to speed up checkpoint loading |
| `MegatronDCPValidationPatch` | Skips torch DCP's shard-overlap / global-plan validation (redundant and slow for mcore) |
| `Qwen3ChatTemplate` / `Qwen3AllowToolTailTemplate` | Fixes the Qwen3.x chat template parsing defects in place / relaxes the `multi_step_tool` check |
| `VLLMLoraWeights` / `VLLMMoEWeights` | vLLM-side LoRA / MoE weight loading adaptation |

NPU and quantization adaptations are functions (`patch_megatron_gdn`, `patch_megatron_moe`, `patch_megatron_norm`, `patch_megatron_optimizer`, `patch_megatron_fsdp_checkpoint`, `apply_awq_compat`, `patch_lora_weight_loader`), called by the model loading path per platform, not through the `Patch` base class.

> Small, model-specific adaptation patches are best placed in a ModelScope / Hugging Face model repository and loaded as plugins, so they can be updated along with upstream versions.

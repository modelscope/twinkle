# Twinkle Kernel module

`twinkle.kernel` provides a mapping-driven kernel replacement interface that reduces "replace one implementation in a model with another" to a single `kernelize(model, mapping)` call. Three things are completely separated: **what to replace** (the mapping key), **which implementation to choose** (`KernelChoice`), and **how to install it** (the installer).

There are only five public symbols:

| Symbol | Purpose |
| --- | --- |
| `kernelize(model, mapping=None)` | Apply `mapping` to `model`, modifying it in place and returning it. When `mapping` is omitted, the built-in `DEFAULT_KERNEL_CONFIG` is applied |
| `KernelChoice(op, backends, installer=None)` | Mapping value: which op this replacement uses and in what priority backends are chosen |
| `DEFAULT_KERNEL_CONFIG` | Built-in default mapping (target → `KernelChoice`); copy, merge, or override it to customize |
| `hub(ref, *, revision=None, version=None, backend=None)` | Build a `HubRef` for use as a mapping value; the actual download is deferred until `kernelize` runs |
| `select_kernel_ops(ops)` | The `DEFAULT_KERNEL_CONFIG` entries whose op is in `ops` (e.g. `['fla']`); raises `ValueError` for an unknown op name |

## Mapping semantics

**Keys (targets) come in two forms**, and combine freely with values:

- A `type[nn.Module]` subclass: replaces **all** instances of that exact type in the model (`m.__class__ = impl_class`, **not including** subclasses)
- A `str` dotted path: `'pkg.mod.ClassName'` (resolved to an `nn.Module` subclass → equivalent to class replacement), `'pkg.mod.ClassName.forward'` (class method → `setattr`), `'pkg.mod.attr'` (module function → `setattr`). When a `transformers.*` family is not installed, it is silently skipped at DEBUG (a missing family is the normal case)

**Values come in three forms**:

- A direct impl (class or function): no backend selection is run; the generic installer installs it directly. The impl class is **not instantiated through `__init__`** and must work correctly using only attributes the original instance already has
- `KernelChoice(op='rms_norm', backends=('npu', 'liger'))`: pick the first available implementation in `backends` order. A backend that is not registered, fails `available()` (with a reason), or raises on load is skipped automatically; if none is available, the original implementation is kept
- `HubRef`: a Hub reference built through `hub(...)`, loaded lazily

## Default config and customization

```python
model = kernelize(model)
# equivalent to
model = kernelize(model, DEFAULT_KERNEL_CONFIG)
```

`DEFAULT_KERNEL_CONFIG` covers: RMSNorm / RoPE / SwiGLU / MoE for Qwen2 / Qwen3 / Qwen3-MoE / Qwen2.5-VL / Qwen3.5 / Qwen3.5-MoE (chain `('npu', 'liger')`, CANN first on NPU); 8 llama-family and 4 gemma-family targets (chain `('liger',)`); plus the logical targets `'sdpa'` (global SDPA installation) and `'fla'` (Qwen3.5 Flash Linear Attention operators on NPU: on Transformers >= 5.15 it swaps only the `causal_conv1d_fn` modeling global, since HF already runs the gated delta rule on fla; older releases swap the layer's operator attributes. The layer forward is never replaced).

**The mapping replaces the default config wholesale rather than incrementing it**: passing only your own few entries means none of the default entries are applied. To tweak the default, copy and merge:

```python
from twinkle.kernel import DEFAULT_KERNEL_CONFIG, KernelChoice, kernelize

model = kernelize(model, {**DEFAULT_KERNEL_CONFIG,
    # rms_norm now prefers liger (falls back to npu automatically if liger is unavailable)
    'transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm':
        KernelChoice(op='rms_norm', backends=('liger', 'npu')),
})
```

`DEFAULT_KERNEL_CONFIG` itself should not be modified in place at runtime.

**Log levels**: with `mapping=None` (the default-config path), fallback/failure logs are all DEBUG (CUDA machines and missing families are the normal case); with an explicitly passed mapping (even a copy-merge of the default config) they are raised to WARNING: the intent is explicit, so a failure to take effect must be reported. Each successful installation has one INFO line:

```text
[kernelize] target=...Qwen3MLP.forward op=swiglu backend=npu installer=default
[kernelize] target=sdpa op=sdpa_attention backend=npu installer=install_sdpa
```

**CUDA behavior**: the default config is uniform across platforms. On CUDA, in the `('npu', 'liger')` chain npu's `available()` is False and it falls through to liger automatically; if liger is not installed the whole chain fails (under the default config it is skipped at DEBUG ≈ no-op).

## Scenario examples

### Pick an implementation by op name (with a fallback order)

```python
model = kernelize(model, {**DEFAULT_KERNEL_CONFIG,
    'transformers.models.qwen3.modeling_qwen3.Qwen3MLP.forward':
        KernelChoice(op='swiglu', backends=('liger', 'npu')),   # liger first, fall back to npu if unavailable
})
```

### Ascend GeGLU

For Gemma 3 training on Ascend, opt in once with `kernelize`. The default Gemma
mapping stays unchanged. The forward pass computes all rows, but GeGLU saves
only valid rows for backward when the batch has right padding.

```python
from twinkle.kernel import KernelChoice, kernelize
from twinkle.kernel.ops.geglu.npu import right_padded_batch

target = 'transformers.models.gemma3.modeling_gemma3.Gemma3MLP.forward'
kernelize(model, {target: KernelChoice(op='geglu', backends=('npu',))})

# For each microbatch, pass the valid prefix lengths from the data collator.
with right_padded_batch(lengths, input_ids.size(1), input_ids.device, check_padding_grad=True):
    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    loss.backward()
```

For a batch padded to width 8, `lengths=[3, 8]` keeps the first three tokens of
the first sequence and all eight of the second. Supply these lengths on the CPU
and include prompt tokens even when their labels are masked. Use this only when
the upstream gradient at every padded MLP output is zero. The check above
synchronizes the device, so disable it after validating the training setup.

Keep the context active through backward for activation checkpointing. Compact
storage supports first-order gradients with `gelu_pytorch_tanh` and matching
FP32 or BF16 projections. Outside the context, the MLP uses its usual activation
and multiplication.

### String key + direct impl (bypassing selection)

```python
from twinkle.kernel import kernelize
from twinkle.kernel.ops.rotary.npu import npu_apply_rotary_pos_emb

model = kernelize(model, {
    'transformers.models.qwen2.modeling_qwen2.apply_rotary_pos_emb':
        npu_apply_rotary_pos_emb,
})
```

### Custom class replacement

```python
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

model = kernelize(model, {Qwen2RMSNorm: MyRMSNorm})
```

### Hub kernels (HF Hub format)

```python
from twinkle.kernel import hub, kernelize

model = kernelize(model, {
    SiluAndMul: hub('kernels-community/activation:SiluAndMul', version=1),
})
```

Exactly one of `revision` and `version` must be passed. `hub(...)` triggers a lazy import of the `kernels` package; if it is not installed, the error message suggests `pip install kernels`.

### GMM (grouped matmul) opt-in

The default config does **not include** the NPU replacement of `transformers.integrations.moe._grouped_mm` (about 8x overhead without Expert Parallelism). Add it explicitly when needed (note: a direct impl has no platform gating, use it only when the NPU environment is confirmed):

```python
from twinkle.kernel.ops.moe.npu import npu_grouped_mm

model = kernelize(model, {**DEFAULT_KERNEL_CONFIG,
    'transformers.integrations.moe._grouped_mm': npu_grouped_mm,
})
```

## Op registration (how to add an op / backend)

Built-in implementations are organized by op under `twinkle/kernel/ops/<op>/`: `__init__.py` does the registration (containing only lazy references and light availability checks; **it must not import optional dependencies directly**), and `<backend>.py` is the implementation itself. Registering = recording that "a backend can provide an implementation for an op":

```python
# twinkle/kernel/ops/swiglu/__init__.py
from ...registry import KernelImpl, is_liger_available, is_npu_available, lazy_import, register_op

register_op(
    'swiglu',
    implementations={
        'npu': KernelImpl(
            load=lazy_import('twinkle.kernel.ops.swiglu.npu:npu_swiglu_forward'),
            available=is_npu_available,
        ),
        'liger': KernelImpl(
            load=lazy_import('twinkle.kernel.ops.swiglu.liger:liger_swiglu_forward'),
            available=is_liger_available,
        ),
    },
)
```

- `KernelImpl.load(target)`: lazy-loading factory, called only when the implementation is selected; it receives the mapping target and can specialize by target family (for example, liger's RMSNorm dispatches by the gemma / qwen3_5 variant)
- `KernelImpl.available()`: returns `(True, None)` for available / `(False, reason)` for unavailable, in which case the next backend is tried; platform and dependency checks are all collected here
- Registering the same op name twice, or empty implementations → `ValueError`
- **Vendor convention**: when an impl brings in an external kernel, the file docstring must state the source repository@commit, the list of local modifications, and a re-sync reminder

### Custom installer

Installation methods other than plain class / attr replacement are provided by the op's own installer (signature `(model, target, impl)`). Priority: `KernelChoice.installer` → `OpDefinition.installer` → generic installer. Example: SDPA writes into the transformers global attention registry:

```python
def install_sdpa(model, target, impl) -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    AttentionInterface._global_mapping['sdpa'] = impl
    ALL_ATTENTION_FUNCTIONS['sdpa'] = impl

register_op('sdpa_attention', implementations={...}, installer=install_sdpa)
```

The default config refers to such ops through a logical target (`'sdpa': KernelChoice(op='sdpa_attention', backends=('npu',))`); the logical target is only an identifier passed to the installer and is not resolved by the generic replacer. A failing installer raises: the model must not be left in a half-installed state the user is unaware of.

## Migration guide (old API → new style)

| Old usage | New style |
| --- | --- |
| `kernelize(model, npu_builtin(model))` | `kernelize(model)` (default config prefers CANN on NPU) |
| `kernelize(model, liger_builtin(model))` | Build an all-liger mapping yourself, or use `{**DEFAULT_KERNEL_CONFIG, ...}` and write the chains of the targets you want to change as `('liger', ...)` |
| `{**npu_builtin(m), **liger_builtin(m)}` merged by hand | `{**DEFAULT_KERNEL_CONFIG, ...}` to override per target |
| `{Qwen3RMSNorm: {'npu': NpuRMSNorm}}` (device-conditional dict) | `{Qwen3RMSNorm: NpuRMSNorm}` or `KernelChoice(op='rms_norm', backends=('npu',))` |
| `from twinkle.kernel.npu_impls.x import ...` | `from twinkle.kernel.ops.<op>.npu import ...` |
| `from twinkle.kernel.liger_impls.x import ...` | `from twinkle.kernel.ops.<op>.liger import ...` |
| `gated_rms_norm` in the `kernels` list | Remove the entry. No replacement is needed. |

`npu_builtin()` / `liger_builtin()` / the device-conditional dict (`{'npu': impl}`) have been removed with no compatibility layer; platform checks are folded into `KernelImpl.available()`. On CUDA, `kernelize(model)` changed from no-op to applying the default config (takes effect when liger is available, ≈ no-op when not installed).

## Environment variables

Only two are kept:

- `TWINKLE_NPU_FLA`: Qwen3.5 FLA switch (on by default; set to `0`/`false` to turn off)
- `TWINKLE_NPU_GATED_RMSNorm_FP32`: enable FP32 computation only for standard RMSNorm (`rms_norm`) on NPU (off by default)

`TransformersModel` and `MultiLoraTransformersModel` take a `kernels` argument
listing `DEFAULT_KERNEL_CONFIG` op names to install, e.g. `kernels=['fla']`
(`kernels: [fla]` in a server model deployment). The entries are selected with
`twinkle.kernel.select_kernel_ops`. Each op's own availability
check decides the platform, so an op unavailable on the current device keeps
the original implementation. With `kernels: [fla]`, Qwen3.5, Qwen3.5-MoE and
Qwen4Exp GatedDeltaNet use Ascend FLA, with or without Ulysses. With
`flash-linear-attention` (and matching `fla-core` for the worker's TorchNPU
and Triton Ascend environment) installed, both non-packed and packed paths use
Ascend FLA operators. If it is not installed, or if `TWINKLE_NPU_FLA=0` is set
before starting the workers, non-packed paths automatically fall back to the
native PyTorch implementation with a warning, whereas `padding_free`/packed
GatedDeltaNet has no PyTorch fallback and requires the Ascend FLA operators.

## Notes

- `m.__class__ = impl_cls` is Python class-replacement magic. The impl class **must** override only `forward` (and helper methods) and must not define `__init__`, otherwise the original instance's attributes get out of step with the impl's expectations
- Exact match: `type(m) is target_cls`. Subclasses that inherit from `target_cls` are not replaced; to replace them, put the subclasses in the mapping too
- Calling `kernelize` multiple times is idempotent (setting `__class__` again when it is already the impl is harmless)
- There is no `unkernelize`: replacement is one-way

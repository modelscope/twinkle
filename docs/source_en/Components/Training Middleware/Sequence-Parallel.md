# Sequence parallel (SP)

Sequence parallel splits long sequences along the sequence dimension across multiple GPUs, so that training can handle sequence lengths beyond a single card's GPU memory. Twinkle implements Ulysses-style sequence parallel, with optional support for derived ring attention.

## Overview

| Concept | Description |
|------|------|
| **SequenceParallelConfig** | SP config dataclass |
| **SequenceParallelStrategy** | Strategy class wrapping the SP lifecycle |
| **SequenceParallel** | Core implementation; handles padding / splitting / gathering |

## Configuration

```python
from twinkle.model.transformers.strategy.sequence_parallel import SequenceParallelConfig

config = SequenceParallelConfig(
    enabled=True,           # enable sequence parallel
    ulysses_size=None,      # Ulysses SP degree (if None, derived automatically from the DeviceMesh)
)
```

## Use with DeviceMesh

Setting `ulysses_size` in `DeviceMesh.from_sizes()` activates SP:

```python
from twinkle.utils import DeviceMesh

# 8 GPUs: 4-way Ulysses SP × 2-way data parallel
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=2,
    ulysses_size=4,
)
```

## How it works

1. **Padding** — input sequences are padded to a length divisible by the SP degree
2. **Split** — the padded input is split evenly along the sequence dimension across SP ranks
3. **Distributed attention** — SDPA and FlashAttention 2/3 are patched to perform Ulysses all-to-all communication before and after the attention computation
4. **Gather** — collect the logps, entropies, values, and requested logits that actually exist, then hand them to the original full-sequence loss

## Supported attention backends

| Backend | Status |
|------|------|
| FlashAttention 2 / 3 | Supports the Ulysses and packed/padding-free paths; needs a compatible kernel |
| SDPA | Supported (non-packed batches only) |
| Derived ring attention | Requires CUDA FlashAttention 2/3; incompatible platforms fail explicitly at initialization |

## Qwen3.5 linear attention

SP automatically detects Qwen3.5 GatedDeltaNet linear-attention layers and applies `Qwen3_5GatedDeltaNetUlyssesPatch`, ensuring sequence parallel is correct under the hybrid attention architecture.

## MoE auxiliary loss

For MoE models, SP automatically installs a forward hook that gathers router logits across SP ranks before the auxiliary loss is computed, ensuring the load-balancing signal is correct.

## Key constraints

- The Ulysses width is `gcd(num_key_value_heads, ulysses_size)`: when the KV head count is not divisible, Ulysses takes only the divisible part and the remaining degree is derived as ring attention (`ulysses × ring = ulysses_size`)
- Packed/padding-free batches require FlashAttention 2 or 3
- Derived ring attention requires `batch_size == 1` (packed format), and each packed sequence's padded length must be divisible by `2 × ring width`
- SP for Qwen3.5 linear attention does not support derived ring attention (an error is raised when ring width > 1)
- `torch.distributed` must already be initialized

## Isolating the SP context per model

Each SequenceParallelStrategy holds its own SequenceParallel context, which stores that model's communication groups, rank, and current batch state, so that algorithms with several models such as dpo can run sp training on all of them at the same time.

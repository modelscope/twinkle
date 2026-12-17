# Hybrid LoRA Training and Service Deployment

Hybrid LoRA is a training method between LoRA and full-parameter fine-tuning: a small number of specified modules train their full weights, while the remaining target modules still use LoRA.

It fits the case where plain LoRA does not have enough expressive power, but full-parameter fine-tuning costs too much to train.

## 1. What Hybrid LoRA is

### Training method

Hybrid LoRA splits the candidate modules into two groups:

- `S_FFT`: trained with full weights (Full Fine-Tuning, FFT).
- The remaining target modules: trained with low-rank LoRA increments.

The forward computation of the two groups can be simplified to:

```text
S_FFT module:   W = W_fft
LoRA module:    W = W_base + scaling * B * A
```

LoRA and FFT parameters use separate learning rates:

```text
LoRA A/B:        lr_lora
FFT full weights: lr_fft
```

### Comparison with LoRA and full-parameter fine-tuning

| Training method | Number of trained parameters | Adaptation capacity | Resource cost |
|---|---:|---|---|
| LoRA | Small | Limited by the LoRA rank | Low |
| Hybrid LoRA | Medium | Key modules can train full weights | Medium |
| Full-parameter fine-tuning | All | All modules can be updated | High |

## 2. How to choose the FFT modules

The core configuration of Hybrid LoRA is `S_FFT`, that is, which modules train with full weights.

You can specify `S_FFT` by hand, or generate it with the spectral allocation method that Twinkle provides. The method analyzes the base model weights:

1. Select the candidate Linear modules in attention and MLP from the Transformer decoder.
2. Run SVD on each candidate weight and analyze its singular value distribution.
3. Combine the effective rank, the energy coverage of the LoRA rank, the condition number, and the spectral decay rate to compute a score for each module.
4. Within the parameter budget given by `fft_ratio`, assign the high-scoring modules to `S_FFT` first.

`fft_ratio` is the target ratio of FFT module parameters to the total parameters of the candidate modules. For example, `fft_ratio=0.1` means trying to select FFT modules within a 10% parameter budget.

The generated allocation file looks like:

```json
{
  "method": "spectral_hybrid_lora",
  "model_id": "ms://Qwen/Qwen3.5-9B",
  "s_fft": [
    "model.layers.0.self_attn.q_proj",
    "model.layers.8.mlp.down_proj"
  ],
  "s_lora": [
    "model.layers.0.self_attn.k_proj"
  ],
  "r": 64,
  "lora_alpha": 128,
  "fft_ratio": 0.1
}
```

Where:

- Single-adapter training uses `s_fft` as the PEFT `modules_to_save` and `s_lora` as the `target_modules`.
- The multi-tenant training service only reads `s_fft`. Modules selected by the client `target_modules` that are not in `s_fft` use LoRA automatically.

Spectral allocation can serve as the default starting point; in practice, you should still adjust `fft_ratio` or edit `s_fft` by hand based on the task results and the GPU memory budget.

## 3. How to train

Twinkle provides two ways to use it:

- **Single-adapter training**: suited to local experiments, algorithm validation, and a single training job.
- **Multi-tenant training service**: suited to multiple clients sharing the same base model.

### 3.1 Single-adapter training

The examples are at:

```text
cookbook/transformers/spectral_hybrid_lora.py
cookbook/transformers/spectral_hybrid_lora.sh
```

Single-adapter training uses the standard `TransformersModel` and PEFT `modules_to_save`. The core configuration is equivalent to:

```python
config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=s_lora,
    modules_to_save=s_fft,
)

model.add_adapter_to_model('default', config)
```

The configuration of `spectral_hybrid_lora.py` is in the constants at the top of the file (`MODEL_ID`, `SPECTRAL_CONFIG`, `SPECTRAL_R`, `SPECTRAL_ALPHA`, `SPECTRAL_FFT_RATIO`, etc.); change the constants as needed. `GENERATE_ALLOCATION_ONLY` separates generation from training:

- Set to `True`: only analyzes the base weights and writes the allocation JSON; it does not load the dataset and does not train.
- Leave at `False`: reads the existing JSON given by `SPECTRAL_CONFIG` and starts training; if the file does not exist, it raises an error directly.

Generating the allocation for the first time requires loading the unsharded full base weights, so use a single process (the script raises an error when `WORLD_SIZE != 1`):

```bash
# First set GENERATE_ALLOCATION_ONLY at the top of the script to True:
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 \
  cookbook/transformers/spectral_hybrid_lora.py
```

After the allocation is generated, set `GENERATE_ALLOCATION_ONLY` back to `False`, adjust the training constants such as the dataset and the learning rate, and start training. You can also refer directly to the multi-GPU training command in `spectral_hybrid_lora.sh`.

### 3.2 Deploy the multi-tenant training service

The server only needs an allocation that contains `s_fft`:

```json
{
  "s_fft": [
    "model.layers.0.self_attn.q_proj",
    "model.layers.8.mlp.down_proj"
  ]
}
```

The example configuration for Qwen3.5-9B is at:

```text
cookbook/client/server/transformer/server_config_hybrid_lora.yaml
```

The key configuration is:

```yaml
args:
  backend: transformers
  model_id: "ms://Qwen/Qwen3.5-9B"

  max_loras: 3
  max_r: 64
  target_modules: all-linear

  hybrid:
    allocation_path: /shared/config/qwen3_5_9b_hybrid_allocation.json
    default_lr_lora: 2.5e-5
    default_lr_fft: 1.0e-6
```

- `max_loras`: the number of adapter slots the service can hold at the same time.
- `max_r`: the maximum rank of the pre-allocated LoRA slots.
- `target_modules`: the LoRA pre-allocation scope on the server.
- `allocation_path`: the `S_FFT` module set shared by all Hybrid adapters.

Each Hybrid adapter has its own LoRA parameters and FFT weights. Plain LoRA adapters are not affected by `S_FFT` and can still use LoRA on those layers.

The Hybrid service needs to create the FFT slots before the FSDP/DDP wrapping, so it does not support `memory_efficient_init=True`. Because the FFT slots hold full weights, take the GPU memory cost into account when you configure `max_loras` and `S_FFT`.

Check and start the service:

```bash
twinkle-server check-config \
  -c cookbook/client/server/transformer/server_config_hybrid_lora.yaml

twinkle-server launch \
  -c cookbook/client/server/transformer/server_config_hybrid_lora.yaml
```

### 3.3 Start Hybrid LoRA training from the client

The complete example is at:

```text
cookbook/client/twinkle/hybrid_self_cognition.py
```

Pass `adapter_mode='hybrid'` explicitly when you create the adapter:

```python
model = MultiLoraTransformersModel(model_id='ms://Qwen/Qwen3.5-9B')

config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules='all-linear',
)

model.add_adapter_to_model(
    'default',
    config,
    adapter_mode='hybrid',
)

model.set_optimizer(
    'Adam',
    lr_lora=2.5e-5,
    lr_fft=1e-6,
)
```

The client only needs to choose the LoRA `target_modules`; the server uses `s_fft` from the allocation to decide which modules use FFT.

Without `adapter_mode='hybrid'`, what gets created is a plain LoRA adapter.

Start the example client:

```bash
export TWINKLE_MODEL_ID=Qwen/Qwen3.5-9B
export TWINKLE_SERVER_URL=http://127.0.0.1:8000
export TWINKLE_SERVER_TOKEN=EMPTY_TOKEN
export TWINKLE_SAVE_DIR=/tmp/twinkle_hybrid_sft_output
export TWINKLE_MAX_STEPS=20

python cookbook/client/twinkle/hybrid_self_cognition.py
```

When the same service needs to offer plain LoRA and Hybrid LoRA at the same time, you only need to choose the corresponding `adapter_mode` in the creation request of each adapter; there is no need to deploy two copies of the base model.

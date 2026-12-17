# Embedding Model Training

Twinkle supports contrastive Embedding model training based on the InfoNCE loss, with built-in in-batch negatives and cross-rank aggregation. This page shows how to train an Embedding model with Twinkle.

---

## Overview

Embedding training uses the following core components:

| Component | Role |
|:-----|:-----|
| `InfonceLoss` | Contrastive loss with in-batch negatives |
| `EmbeddingMetric` | Tracks positive/negative pair similarity and loss |
| `TransformersModel` | Trainable Embedding model (LoRA or full-parameter) |
| `InputProcessor` | Processes anchor/positive pairs into features |

### Data format

Each training sample is an **(anchor, positive)** pair. In the Embedding feature tensors:

```
embeddings: [anchor_0, positive_0, anchor_1, positive_1, ...]
labels:     [       1,         0,        1,          0, ...]
```

- `labels=1` marks the start of a new group (anchor)
- `labels=0` marks the positive/negative inside a group

---

## Basic Embedding training

Minimal Embedding training script that uses DDP:

```python
import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_logger
from twinkle.dataloader import DataLoader
from twinkle.loss import InfonceLoss
from twinkle.metric import EmbeddingMetric
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.template import Qwen3_5Template

logger = get_logger()

# --- Configuration ---
MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
MODEL_GPUS = 4
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
TEMPERATURE = 0.07
EMB_MAX_LENGTH = 8192

# --- Initialization ---
device_groups = [
    DeviceGroup(name='model', ranks=list(range(MODEL_GPUS)), device_type='GPU'),
]
model_mesh = DeviceMesh.from_sizes(world_size=MODEL_GPUS, dp_size=MODEL_GPUS)
twinkle.initialize(mode='ray', nproc_per_node=MODEL_GPUS, groups=device_groups)

# --- Model ---
model = TransformersModel(
    model_id=MODEL_ID,
    device_mesh=model_mesh,
    remote_group='model',
    ddp_config={'find_unused_parameters': True},
)
model.set_processor(InputProcessor)
model.set_loss(InfonceLoss, temperature=TEMPERATURE, use_batch=True)
model.set_optimizer(optimizer_cls='AdamW', lr=LEARNING_RATE)
model.set_lr_scheduler(
    scheduler_cls='CosineWarmupScheduler',
    num_warmup_steps=200,
    num_training_steps=total_steps,
)
model.add_metric(EmbeddingMetric, is_training=True)

# --- Template ---
template = Qwen3_5Template(
    model_id=MODEL_ID,
    max_length=EMB_MAX_LENGTH,
    enable_thinking=False,
)

# --- Training loop ---
for step, batch in enumerate(dataloader):
    # batch: list of features containing anchor/positive pairs
    model.forward_backward(inputs=batch, task='embedding')
    model.clip_grad_and_step(gradient_accumulation_steps=1)

    if step % 10 == 0:
        metric = model.calculate_metric(is_training=True)
        logger.info(f'Step {step}: {metric}')
```

### Key parameters

| Parameter | Recommended value | Description |
|:----|:------|:-----|
| `temperature` | 0.05–0.1 | Lower makes the contrast sharper; 0.07 keeps gradients flowing until cosine > 0.75 |
| `use_batch` | True | Enables cross-sample in-batch negatives for higher efficiency |
| `hard_negatives` | None or 7 | Fixes the number of negatives per sample; None uses all in-batch negatives |
| `find_unused_parameters` | True | Required for Embedding models (only the last hidden state produces gradients) |

---

## Train through the Twinkle Client

Besides using the bare library `TransformersModel` directly, you can also drive Embedding training on the server over HTTP through `MultiLoraTransformersModel` from `twinkle_client`. The usage is the same as the bare library; you only need to call the existing methods in the right order.

### Full call order

Embedding training through the client follows the same call order as the bare library:

```
set_processor('InputProcessor')
  -> set_loss('InfonceLoss', ...)
  -> set_optimizer('Adam', ...)
  -> add_metric('EmbeddingMetric', is_training=True)
  -> loop: forward_backward(inputs=mb, task='embedding') + clip_grad_and_step(...)
  -> calculate_metric(is_training=True)
```

Unlike the bare library, the client side passes in **class name strings** (such as `'InfonceLoss'`, `'EmbeddingMetric'`, `'InputProcessor'`), which the server resolves into the corresponding core library classes.

### Example

```python
from peft import LoraConfig
from twinkle_client import init_twinkle_client

# --- Connect to the running Twinkle server ---
client = init_twinkle_client(base_url='http://127.0.0.1:8000', api_key='EMPTY_TOKEN')

# --- Build the client model with a LoRA adapter for embedding ---
model = client.model('ms://Qwen/Qwen3.5-4B')
model.add_adapter_to_model('emb_adapter', LoraConfig(target_modules='all-linear'))
model.set_template('Qwen3_5Template')

# --- Configure the embedding-training pipeline (order matters) ---
# NOTE: pass class names as strings; the server resolves them to core-lib classes.
model.set_processor('InputProcessor')
model.set_loss('InfonceLoss', temperature=0.07, use_batch=True, hard_negatives=None)
model.set_optimizer('Adam', lr=1e-4)
model.add_metric('EmbeddingMetric', is_training=True)

# --- Training loop ---
for step, mb in enumerate(minibatches):
    # `task='embedding'` is forwarded through the /twinkle/* protocol as an extra
    # kwarg and selects the embedding pooling + InfoNCE loss path on the server.
    model.forward_backward(inputs=mb, task='embedding')
    model.clip_grad_and_step(max_grad_norm=1.0)

# --- Read back embedding metrics (pos_sim / neg_sim / loss) ---
metric = model.calculate_metric(is_training=True)
```

**No manual apply_patch is needed.** As long as you pass `task='embedding'` to `forward_backward` (or `forward_only`), the server switches to embedding mode automatically for that `forward` and rolls back automatically afterwards; you do **not** need to call `apply_patch(...)` explicitly. So after `forward_backward(task='embedding')`, calling `forward_only` without `task` on the same adapter still returns normal vocabulary-dimension `logits`; the two do not interfere with each other.

After you create the adapter and configure the template, you need to set the processor, loss, and optimizer explicitly; add metrics as needed. For a complete runnable example, including saving after training, see `cookbook/client/twinkle/embedding.py`. For the meaning and suggested values of each parameter, see "Key parameters" above.

---

## Metrics to watch

`EmbeddingMetric` reports the key training signals:

| Metric | Meaning |
|:----|:-----|
| `pos_sim` | Mean cosine similarity of anchor-positive pairs (target > 0.8) |
| `neg_sim` | Mean similarity of anchor-negative pairs (target < 0.3) |
| `loss` | InfoNCE loss value |
| `grad_norm` | Gradient norm |

A healthy run shows `pos_sim` rising steadily and `neg_sim` staying flat or falling. If `pos_sim` saturates near 1.0 too early, lower the temperature.

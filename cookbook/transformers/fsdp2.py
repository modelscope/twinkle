import os
from pathlib import Path

from peft import LoraConfig
from tqdm import tqdm
from torch.optim import Muon  # PyTorch 2.9+; matrix-orthogonalized momentum optimizer.

import twinkle
from twinkle import DeviceMesh, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle.utils.framework import Torch
from twinkle.kernel import kernelize

logger = get_logger()

# Cookbook configuration.
FSDP_SIZE = 2
DP_SIZE = 4
MODE = 'local'
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
MAX_LENGTH = 8192
TRUNCATION_STRATEGY = 'raise'
MODEL_NAME = 'twinkle大模型'
MODEL_AUTHOR = 'ModelScope社区'
OUTPUT_DIR = './output/fsdp2'
ADAPTER_NAME = 'default'
EVAL_SAMPLES = 100
BATCH_SIZE = 8
TRAIN_SAMPLES = 1000
ENABLE_LIGER = False
ENABLE_FUSED_CE = True
LORA_CONFIG = {'target_modules': 'all-linear', 'r': 8, 'lora_alpha': 32, 'lora_dropout': 0.05}
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 0.0001
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 5
RESUME_FROM_CHECKPOINT = None
RESUME_ONLY_MODEL = False
IGNORE_DATA_SKIP = False
EVAL_INTERVAL = 40
LOG_INTERVAL = 20

device_mesh = DeviceMesh.from_sizes(fsdp_size=FSDP_SIZE, dp_size=DP_SIZE)
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)


def build_dataset(num_samples: int) -> Dataset:
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(num_samples)))
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID,
                        max_length=MAX_LENGTH,
                        truncation_strategy=TRUNCATION_STRATEGY)
    dataset.map(SelfCognitionProcessor(
        MODEL_NAME,
        MODEL_AUTHOR,
    ))
    dataset.encode()
    return dataset


def save_checkpoint(model: TransformersModel, checkpoint_name: str, dataloader: DataLoader):
    model.save(
        checkpoint_name,
        output_dir=OUTPUT_DIR,
        adapter_name=ADAPTER_NAME,
        save_optimizer=True,
        consumed_train_samples=dataloader.get_state()['consumed_train_samples'],
    )


def evaluate(model):
    eval_samples = EVAL_SAMPLES or 100
    dataloader = DataLoader(dataset=build_dataset(eval_samples), batch_size=BATCH_SIZE)
    for batch in tqdm(dataloader):
        model.forward_only(inputs=batch)
        model.calculate_loss()
    return model.calculate_metric(is_training=False)


def train():
    train_samples = TRAIN_SAMPLES or 1000
    dataset = build_dataset(train_samples)
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    model = TransformersModel(model_id=MODEL_ID)
    # Discover the actual decoder-layer class name(s) from the live model — the
    # ``model_type.title() + 'DecoderLayer'`` heuristic misnames MoE models
    # (e.g. ``qwen3_5_moe`` -> ``Qwen3_5_MoeDecoderLayer`` vs the real
    # ``Qwen3_5MoeDecoderLayer``).
    discovered = {type(m).__name__ for m in model.model.modules()
                  if type(m).__name__.endswith('DecoderLayer')}
    model.model._no_split_modules = list(discovered) or [model.model.config.model_type.title() + 'DecoderLayer']
    # Kernel mode: torch (TWINKLE_TORCH_BASELINE=1, no fusion) | npu (default,
    # CANN + FLA via DEFAULT_KERNEL_CONFIG). `ENABLE_LIGER` gates the fused-CE
    # loss below; per-layer kernels stay on CANN on NPU (the default config's
    # npu-first chains), matching the old npu+liger mode after CANN preference.
    # To force Liger per-layer kernels, pass a custom mapping with liger-first
    # KernelChoice chains — see Kernel.md.
    _torch_baseline = os.environ.get('TWINKLE_TORCH_BASELINE', '').lower() in ('1', 'true', 'yes')
    if not _torch_baseline:
        model = kernelize(model)

    # `ENABLE_LIGER` gates ONLY the fused-CE loss here — per-layer kernels
    # above come from kernelize(model)'s default config regardless of the flag.
    # With `enable_fused_ce=True` (default) it enables the
    # LigerFusedLinearCrossEntropyLoss, whose ``fused_lm_head`` flag makes every forward
    # skip the lm_head GEMM (TransformersFusedCEPatch), so the (B,T,V) logits tensor is
    # never materialised; no task switch is involved. Pass `ENABLE_FUSED_CE = False` to
    # keep the standard CE loss. The loss is device-agnostic: on NPU/CUDA it
    # auto-falls-back to materialised CE if the fused kernel raises for a
    # given shape (defensive).
    _use_fused_ce = ENABLE_LIGER and ENABLE_FUSED_CE

    lora_config = LoraConfig(**LORA_CONFIG)
    model.add_adapter_to_model(
        ADAPTER_NAME, lora_config,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
    # Muon optimizes 2D hidden-layer weight matrices via Newton-Schulz orthogonalization.
    # In LoRA training the trainable params are exclusively lora_A / lora_B (both 2D),
    # so Muon applies cleanly without an AdamW fallback for 1D params.
    # ``adjust_lr_fn='match_rms_adamw'`` rescales the orthogonalized update so the same
    # lr / weight_decay tuned for AdamW can be reused directly (Moonshot Muon recipe).
    model.set_optimizer(
        optimizer_cls=Muon,
        lr=LEARNING_RATE,
        adjust_lr_fn='match_rms_adamw',
    )

    # Add LRScheduler for lora `default`
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS,
        num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader))
    if _use_fused_ce:
        model.set_loss('LigerFusedLinearCrossEntropyLoss', adapter_name=ADAPTER_NAME,
                       reduction='sum')

    if RESUME_FROM_CHECKPOINT:
        checkpoint_path = Path(RESUME_FROM_CHECKPOINT).expanduser().resolve()
        progress = model.resume_from_checkpoint(
            str(checkpoint_path),
            resume_only_model=RESUME_ONLY_MODEL,
            adapter_name=ADAPTER_NAME)
        if not IGNORE_DATA_SKIP:
            dataloader.resume_from_checkpoint(progress['consumed_train_samples'])

    logger.info(get_device_placement())
    logger.info(model.get_train_configs())
    logger.info(f'Total steps: {len(dataloader)}')
    optimizer_group = model.optimizer_group[ADAPTER_NAME]
    best_loss = float('inf')
    eval_interval = EVAL_INTERVAL or 40
    if _use_fused_ce:
        # One-time cross-rank + device drain before the first fused-CE step.
        # Under accelerate-FSDP2 the first forward lazily runs fully_shard init
        # (collectives) and the fused-CE loss issues an ad-hoc lm_head.weight
        # full_tensor() gather after the (identity) lm_head forward; if ranks
        # enter the loop slightly desynchronised (asymmetric setup), the
        # collective streams order differently across ranks and the first
        # backward deadlocks (rank A in autograd backward, rank B already in
        # the Muon optimizer's DTensor redistribution). A single barrier +
        # device sync re-aligns the ranks; later steps stay aligned because
        # the fused-CE + FSDP2 collectives are rank-symmetric. liger_bench.py
        # avoids this with a per-step _synchronize(); one pre-loop drain is
        # sufficient (verified on 35B MoE, 4x Ascend, FSDP2).
        import torch
        import torch.distributed as _dist
        if _dist.is_available() and _dist.is_initialized():
            _dist.barrier()
        if Torch.is_npu_available():
            torch.npu.synchronize()
        if Torch.is_gpu_available():
            torch.cuda.synchronize()
        logger.info('[fsdp2] fused-CE: pre-loop barrier+device-sync drain applied')
    for batch in dataloader:
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step()
        cur_step = optimizer_group.cur_step
        if cur_step % LOG_INTERVAL == 0:
            metric = model.calculate_metric(is_training=True)
            logger.info(f'Current is step {cur_step} of {len(dataloader)}, metric: {metric}')
        if cur_step > 0 and cur_step % eval_interval == 0:
            metrics = evaluate(model)
            logger.info(f'Eval metric: {metrics}')
            metrics['step'] = cur_step
            current_loss = float(metrics['loss'])
            if current_loss < best_loss:
                save_checkpoint(model, f'checkpoint-{cur_step}', dataloader)
                best_loss = current_loss
    save_checkpoint(model, 'last-checkpoint', dataloader)


if __name__ == '__main__':
    train()

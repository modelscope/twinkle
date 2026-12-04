# Copyright (c) ModelScope Contributors. All rights reserved.
"""EP + FSDP2 + LoRA SFT cookbook for Qwen3.5-MoE.

Run on 8 GPUs:
    torchrun --nproc-per-node=8 cookbook/transformers/ep_fsdp2_lora_qwen3_5_moe.py
"""
from pathlib import Path
import os

from peft import LoraConfig
from transformers import AutoConfig

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle.utils.framework import Torch
from twinkle.kernel import kernelize

logger = get_logger()

# Cookbook configuration.
FSDP_SIZE = 8
DP_SIZE = 1
EP_SIZE = 8
MODE = 'local'
LORA_R = 8
LORA_ALPHA = 32
OUTPUT_DIR = './output'
ADAPTER_NAME = 'default'
SAVE_OPTIMIZER = True
MODEL_ID = 'ms://Qwen/Qwen3.6-35B-A3B'
TRAIN_SAMPLES = None
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MAX_LENGTH = 8192
TRUNCATION_STRATEGY = 'raise'
MODEL_NAME = 'twinkle'
MODEL_AUTHOR = 'ModelScope'
BATCH_SIZE = 8
ENABLE_LIGER = False
ENABLE_FUSED_CE = True
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER_CLS = 'AdamW'
LEARNING_RATE = 0.0001
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 0
RESUME_FROM_CHECKPOINT = None
RESUME_ONLY_MODEL = 0
IGNORE_DATA_SKIP = 0
MAX_GRAD_NORM = 1.0
LOG_INTERVAL = 4

ENABLE_EP = 1

device_mesh = DeviceMesh.from_sizes(
    fsdp_size=FSDP_SIZE,
    dp_size=DP_SIZE,
    ep_size=EP_SIZE,
    device_type=Platform.get_platform().device_prefix(),
)
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)


def _build_lora_config():
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules='all-linear',
        target_parameters=['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'],
    )


def save_checkpoint(model: TransformersModel, checkpoint_name: str, dataloader: DataLoader):
    return model.save(
        name=checkpoint_name,
        output_dir=OUTPUT_DIR,
        adapter_name=ADAPTER_NAME,
        save_optimizer=SAVE_OPTIMIZER,
        consumed_train_samples=dataloader.get_state()['consumed_train_samples'],
    )


def train():
    from twinkle.hub import HubOperation
    config = AutoConfig.from_pretrained(
        HubOperation.download_model(MODEL_ID, ignore_model=True),
        trust_remote_code=True,
    )
    text_config = getattr(config, 'text_config', config)
    if hasattr(text_config, 'use_cache'):
        text_config.use_cache = False

    # Slice the dataset to the training budget (default 320, matching the other
    # cookbooks) so encoding the full LongAlpaca set (~12k examples) doesn't
    # dominate runtime; this is a data-amount knob, not a sharding/batch change.
    _train_samples = TRAIN_SAMPLES or 320
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(_train_samples)))
    try:
        dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID,
                             max_length=MAX_LENGTH,
                             truncation_strategy=TRUNCATION_STRATEGY)
    except ValueError:
        dataset.set_template('Qwen3_5Template', model_id=MODEL_ID,
                            max_length=MAX_LENGTH,
                            truncation_strategy=TRUNCATION_STRATEGY)
    dataset.map(SelfCognitionProcessor(
        MODEL_NAME,
        MODEL_AUTHOR,
    ))
    dataset.encode(batched=True)
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE, device_mesh=device_mesh)

    model = TransformersModel(
        model_id=MODEL_ID,
        config=config,
        device_mesh=device_mesh,
        strategy='native_fsdp',
        fsdp_config={
            'expert_parallel': {
                'enabled': ENABLE_EP,
                'router_dtype': 'fp32',
                'keep_router_logits': False,
            },
            # Optional per-field precision overrides (native FSDP2 only), e.g. BF16 compute
            # with FP32 gradient reduction; omitted fields follow the `mixed_precision` base.
            # 'mixed_precision': {'param_dtype': 'bf16', 'reduce_dtype': 'fp32'},
        },
    )
    # Kernel mode: torch (TWINKLE_TORCH_BASELINE=1, no fusion) | npu (default,
    # CANN + FLA via DEFAULT_KERNEL_CONFIG). `ENABLE_LIGER` gates the fused-CE
    # loss below; per-layer kernels stay on CANN on NPU (the default config's
    # npu-first chains). To force Liger per-layer kernels, pass a custom
    # mapping with liger-first KernelChoice chains — see Kernel.md.
    # Sharding/batch are unchanged across modes.
    _torch_baseline = os.environ.get('TWINKLE_TORCH_BASELINE', '').lower() in ('1', 'true', 'yes')
    if not _torch_baseline:
        model = kernelize(model)
    _use_fused_ce = ENABLE_LIGER and not _torch_baseline and ENABLE_FUSED_CE
    lora_cfg = _build_lora_config()
    model.add_adapter_to_model(ADAPTER_NAME, lora_cfg,
                               gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
    model.set_optimizer(OPTIMIZER_CLS, lr=LEARNING_RATE, foreach=False)
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS,
        num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader),
    )
    if _use_fused_ce:
        model.set_loss('LigerFusedLinearCrossEntropyLoss', adapter_name=ADAPTER_NAME,
                       reduction='sum')

    if RESUME_FROM_CHECKPOINT:
        checkpoint_path = Path(RESUME_FROM_CHECKPOINT).expanduser().resolve()
        kwargs = {}
        if ADAPTER_NAME:
            kwargs['adapter_name'] = ADAPTER_NAME
        progress = model.resume_from_checkpoint(
            str(checkpoint_path), resume_only_model=RESUME_ONLY_MODEL, **kwargs)
        if not IGNORE_DATA_SKIP:
            dataloader.resume_from_checkpoint(progress['consumed_train_samples'])

    logger.info(get_device_placement())
    logger.info(model.get_train_configs())
    logger.info(
        f'Total steps: {len(dataloader)}, batch_size={BATCH_SIZE}, '
        f'grad_accum={GRADIENT_ACCUMULATION_STEPS}, '
        f'enable_ep={ENABLE_EP}, output_dir={OUTPUT_DIR}')

    optimizer_group = model.optimizer_group[ADAPTER_NAME]
    if _use_fused_ce:
        import torch
        import torch.distributed as _dist
        if _dist.is_available() and _dist.is_initialized():
            _dist.barrier()
        if Torch.is_npu_available():
            torch.npu.synchronize()
        if Torch.is_gpu_available():
            torch.cuda.synchronize()
    for batch in dataloader:
        if callable(batch):
            batch = batch()
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step(max_grad_norm=MAX_GRAD_NORM,
                                gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
        cur_step = optimizer_group.cur_step
        if cur_step > 0 and cur_step % LOG_INTERVAL == 0:
            metric = model.calculate_metric(is_training=True)
            if callable(metric):
                metric = metric()
            logger.info(f'Current is step {cur_step} of {len(dataloader)}, metric: {metric}')

    final_checkpoint = save_checkpoint(model, 'checkpoint-final', dataloader)
    logger.info(f'Saved final adapter to {final_checkpoint}')


if __name__ == '__main__':
    train()

# Copyright (c) ModelScope Contributors. All rights reserved.
"""EP + FSDP2 + LoRA SFT cookbook for DeepSeek-V4.

Run on 8 GPUs:
    torchrun --nproc-per-node=8 cookbook/transformers/ep_fsdp2_lora_deepseek_v4.py
"""
import os
from pathlib import Path

from peft import LoraConfig
from transformers import AutoConfig

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor

logger = get_logger()

# Cookbook configuration.
FSDP_SIZE = int(os.environ.get('WORLD_SIZE', '64'))
DP_SIZE = 1
EP_SIZE = int(os.environ.get('WORLD_SIZE', '64'))
MODE = 'local'
LORA_R = 8
LORA_ALPHA = 32
OUTPUT_DIR = './output_dsv4_multinode'
ADAPTER_NAME = 'default'
SAVE_OPTIMIZER = True
MODEL_ID = 'ms://deepseek-ai/DeepSeek-V4-Flash-bf16'
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'DeepseekV4Template'
MAX_LENGTH = 2048
MODEL_NAME = 'twinkle'
MODEL_AUTHOR = 'ModelScope'
BATCH_SIZE = 64
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER_CLS = 'AdamW'
LEARNING_RATE = 0.0001
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 5
RESUME_FROM_CHECKPOINT = None
RESUME_ONLY_MODEL = False
IGNORE_DATA_SKIP = False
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
        exclude_modules=['o_a_proj'],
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
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    text_config = getattr(config, 'text_config', config)
    if hasattr(text_config, 'use_cache'):
        text_config.use_cache = False

    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID))
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID,
                         max_length=MAX_LENGTH)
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
        memory_efficient_init=True,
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
    lora_cfg = _build_lora_config()
    model.add_adapter_to_model(ADAPTER_NAME, lora_cfg,
                               gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
    model.set_optimizer(OPTIMIZER_CLS, lr=LEARNING_RATE, foreach=False)
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS,
        num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader),
    )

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

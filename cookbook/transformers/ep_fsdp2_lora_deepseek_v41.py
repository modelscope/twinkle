# Copyright (c) ModelScope Contributors. All rights reserved.
"""EP + FSDP2 + LoRA SFT cookbook for DeepSeek-V4.1 with vLLM-Ascend rollout alignment.

Run on 8 NPUs/GPUs:
    torchrun --nproc-per-node=8 cookbook/transformers/ep_fsdp2_lora_deepseek_v41.py

Set ``EXCLUDE_WO_A = True`` when serving under topologies where ``n_local_groups != 1``
or ``--fully-sharded-loras`` is enabled on Ascend.

Matching vLLM-Ascend serving / ``VLLMEngine`` flags for the resulting 3D fused MoE LoRA:
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve /path/to/DeepSeek-V4.1 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --enable-lora --enable-mixed-moe-lora-format \
        --max-loras 1 --max-lora-rank 8 \
        --lora-modules '{"name":"dsv41-lora","path":"/path/to/checkpoint-final","is_3d_lora_weight":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_fused_mc2":0}'

Notes:
    - Keep ``data_parallel_size=1`` when serving routed-expert MoE LoRA on Ascend NPU.
    - ``vision`` and ``aligner`` modules stay frozen to match vLLM-Ascend ``lora_skip_prefixes``.
    - Use ``--max-lora-rank`` in ``{8, 16, 32, 64}`` (with ``r <= max_lora_rank``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger

if TYPE_CHECKING:
    from twinkle.dataloader import DataLoader
    from twinkle.model import TransformersModel

logger = get_logger()

ASCEND_SUPPORTED_LORA_RANKS = (8, 16, 32, 64)
MOE_3D_TARGET_PARAMETERS = ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj')
_FROZEN_MULTIMODAL_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:vision|aligner)(?:\..*|$)'
_WO_A_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:wo_a|o_a_proj)$'

# Cookbook configuration.
FSDP_SIZE = int(os.environ.get('WORLD_SIZE', '8'))
DP_SIZE = 1
EP_SIZE = int(os.environ.get('WORLD_SIZE', '8'))
MODE = 'local'
LORA_R = 8
LORA_ALPHA = 32
LORA_TARGET_MODULES: str | list[str] = 'all-linear'
ADAPTER_NAME = 'default'
ENABLE_EP = True
EXCLUDE_WO_A = False
OUTPUT_DIR = './output_dsv41_lora'
SAVE_OPTIMIZER = True
MODEL_ID = '/path/to/DeepSeek-V4.1'
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'DeepseekV4Template'
MAX_LENGTH = 2048
MODEL_NAME = 'twinkle'
MODEL_AUTHOR = 'ModelScope'
BATCH_SIZE = 64
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER_CLS = 'AdamW'
LEARNING_RATE = 1e-4
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 5
RESUME_FROM_CHECKPOINT: str | None = None
RESUME_ONLY_MODEL = False
IGNORE_DATA_SKIP = False
MAX_GRAD_NORM = 1.0
LOG_INTERVAL = 4


def _build_lora_config(
    lora_r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    *,
    enable_ep: bool = ENABLE_EP,
    exclude_wo_a: bool = EXCLUDE_WO_A,
    target_modules: str | list[str] = LORA_TARGET_MODULES,
) -> LoraConfig:
    """Build a DeepSeek-V4.1 ``LoraConfig`` aligned with vLLM-Ascend serving constraints."""
    if lora_r not in ASCEND_SUPPORTED_LORA_RANKS:
        logger.warning(
            'DeepSeek-V4.1 LoRA rank r=%s is outside Ascend supported max_lora_rank values %s; '
            'set r in %s (and max_lora_rank >= r) for vLLM-Ascend rollout.',
            lora_r,
            ASCEND_SUPPORTED_LORA_RANKS,
            ASCEND_SUPPORTED_LORA_RANKS,
        )

    exclude_modules = _FROZEN_MULTIMODAL_EXCLUDE_PATTERN
    if exclude_wo_a:
        exclude_modules = f'{_FROZEN_MULTIMODAL_EXCLUDE_PATTERN}|{_WO_A_EXCLUDE_PATTERN}'

    target_parameters: list[str] | None = list(MOE_3D_TARGET_PARAMETERS) if enable_ep else None
    return LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        exclude_modules=exclude_modules,
        target_parameters=target_parameters,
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
    from transformers import AutoConfig

    from twinkle.dataloader import DataLoader
    from twinkle.dataset import Dataset, DatasetMeta
    from twinkle.model import TransformersModel
    from twinkle.preprocessor import SelfCognitionProcessor

    device_mesh = DeviceMesh.from_sizes(
        fsdp_size=FSDP_SIZE,
        dp_size=DP_SIZE,
        ep_size=EP_SIZE,
        device_type=Platform.get_platform().device_prefix(),
    )
    twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)

    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    text_config = getattr(config, 'text_config', config)
    if hasattr(text_config, 'use_cache'):
        text_config.use_cache = False

    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID))
    dataset.set_template(
        TEMPLATE_CLS,
        model_id=MODEL_ID,
        max_length=MAX_LENGTH,
    )
    dataset.map(SelfCognitionProcessor(MODEL_NAME, MODEL_AUTHOR))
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
            }
        },
    )
    lora_cfg = _build_lora_config(
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        enable_ep=ENABLE_EP,
        exclude_wo_a=EXCLUDE_WO_A,
        target_modules=LORA_TARGET_MODULES,
    )
    model.add_adapter_to_model(
        ADAPTER_NAME,
        lora_cfg,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    )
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
            str(checkpoint_path),
            resume_only_model=RESUME_ONLY_MODEL,
            **kwargs,
        )
        if not IGNORE_DATA_SKIP:
            dataloader.resume_from_checkpoint(progress['consumed_train_samples'])

    logger.info(get_device_placement())
    logger.info(model.get_train_configs())
    logger.info(
        f'Total steps: {len(dataloader)}, batch_size={BATCH_SIZE}, '
        f'grad_accum={GRADIENT_ACCUMULATION_STEPS}, '
        f'enable_ep={ENABLE_EP}, exclude_wo_a={EXCLUDE_WO_A}, output_dir={OUTPUT_DIR}')

    optimizer_group = model.optimizer_group[ADAPTER_NAME]
    for batch in dataloader:
        if callable(batch):
            batch = batch()
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step(
            max_grad_norm=MAX_GRAD_NORM,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        )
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

# Copyright (c) ModelScope Contributors. All rights reserved.
"""EP + FSDP2 + LoRA SFT cookbook for Qwen4-MoE (e.g. Qwen4-35B-A3B) with vLLM-Ascend alignment.

Prerequisites:
    - ``transformers`` with native ``qwen4_moe`` / ``qwen4_exp`` support (``transformers>=5.26.0``).
    - BF16 base checkpoint weights (e.g. ``Qwen/Qwen4-35B-A3B``). ``memory_efficient_init=True``
      loads the checkpoint once per node (avoiding 8x CPU duplication), and under LoRA the frozen
      ~20B (~38 GiB BF16) PLE n-gram embedding table is automatically pinned to host CPU memory
      and shared across intra-node ranks via ``HostEmbedding`` (preferring unlinked ``/dev/shm``
      mapping with automatic chunked CPU Gloo fallback) so it never touches accelerator HBM.

Run on 8 GPUs / Ascend NPUs (adjust ``--nproc-per-node`` to match your node):
    torchrun --nproc-per-node=8 cookbook/transformers/ep_fsdp2_lora_qwen4_moe.py

Default LoRA target contract aligned with vLLM / vLLM-Ascend ``packed_modules_mapping``:
    - QSA attention (10 full-attention layers): ``q_proj`` / ``k_proj`` / ``v_proj`` -> ``qkv_proj``,
      ``o_proj`` -> ``o_proj``.
    - GatedDeltaNet (30 linear-attention layers): ``in_proj_qkv`` / ``in_proj_z`` -> ``in_proj_qkvz``,
      ``in_proj_b`` / ``in_proj_a`` -> ``in_proj_ba``, ``out_proj`` -> ``out_proj``.
    - Shared expert: ``mlp.shared_expert.{gate_proj,up_proj}`` -> ``gate_up_proj``, ``down_proj``.
    - 256E 3D routed experts (when ``ENABLE_EP=True``): ``mlp.experts.{gate_up_proj,down_proj}``
      (exported in PEFT ``ParamWrapper`` format: ``experts.base_layer.{lora_A,lora_B}`` for
      ``gate_up_proj`` and ``experts.{lora_A,lora_B}`` for ``down_proj``, matching vLLM
      ``is_3d_lora_weight=True`` / ``--enable-mixed-moe-lora-format``).

High-risk / non-rollout Qwen4 branches excluded by default:
    - Multimodal tower: ``visual`` / ``vision`` / ``merger``.
    - 4-stream HyperConnection: ``attn_hyper_connection`` / ``mlp_hyper_connection``
      (``input_mix_weight_down`` / ``input_mix_weight_up`` / ``block_inject_weight``), avoiding
      3-slice padded packing and fused HC kernel incompatibility.
    - PLE branch: ``ple`` (``key_proj`` / ``value_proj`` and host-pinned 20B ``ngram_embedding``).
    - QSA indexer: ``indexer`` (``index_qk_proj``), avoiding conditional fusion mismatch.
    - Router & scalar gate: ``gate`` and ``shared_expert_gate`` (dim=1 linear).
    - Speculative draft layers: ``mtp``.

Matching vLLM / vLLM-Ascend serving flags for the resulting 3D fused MoE LoRA:
    vllm serve /path/to/Qwen4-35B-A3B \
        --tensor-parallel-size 4 --enable-expert-parallel \
        --enable-lora --enable-mixed-moe-lora-format \
        --max-loras 1 --max-lora-rank 8 \
        --lora-modules '{"name":"qwen4-lora","path":"/path/to/checkpoint-final","is_3d_lora_weight":true}'
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from peft import LoraConfig
from typing import TYPE_CHECKING

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger

if TYPE_CHECKING:
    from twinkle.dataloader import DataLoader
    from twinkle.model import TransformersModel

logger = get_logger()

QWEN4_SUPPORTED_MODEL_TYPES = ('qwen4_moe', 'qwen4_exp', 'qwen4')
ASCEND_SUPPORTED_LORA_RANKS = (8, 16, 32, 64)
MOE_3D_TARGET_PARAMETERS = ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj')

_FROZEN_MULTIMODAL_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:visual|vision|vision_tower|merger|multi_modal_projector)(?:\..*|$)'
_FROZEN_HYPER_CONNECTION_EXCLUDE_PATTERN = (
    r'(?:^|.*\.)(?:attn_hyper_connection|mlp_hyper_connection|hyper_connection|hyper_connection_mixer'
    r'|input_mix_weight_down|input_mix_weight_up|block_inject_weight)(?:\..*|$)')
_FROZEN_PLE_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:ple|ple_embedding|ngram_embedding)(?:\..*|$)'
_FROZEN_INDEXER_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:indexer|index_qk_proj)(?:\..*|$)'
_FROZEN_ROUTER_AND_GATE_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:gate|shared_expert_gate|lm_head)$'
_FROZEN_MTP_EXCLUDE_PATTERN = r'(?:^|.*\.)mtp(?:\..*|$)'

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
MEMORY_EFFICIENT_INIT = True
INCLUDE_HC_LORA = False
INCLUDE_PLE_LORA = False
OUTPUT_DIR = './output_qwen4_moe_lora'
SAVE_OPTIMIZER = True
MODEL_ID = 'ms://Qwen/Qwen4-35B-A3B'
TRAIN_SAMPLES = 320
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MAX_LENGTH = 2048
MODEL_NAME = 'twinkle'
MODEL_AUTHOR = 'ModelScope'
BATCH_SIZE = 8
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


def _read_local_model_type(model_id: str) -> str | None:
    config_path = Path(model_id).expanduser() / 'config.json'
    if not config_path.is_file():
        return None
    try:
        data = json.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None
    model_type = data.get('model_type') if isinstance(data, dict) else None
    return model_type if isinstance(model_type, str) else None


def _has_local_auto_map(model_id: str) -> bool:
    config_path = Path(model_id).expanduser() / 'config.json'
    if not config_path.is_file():
        return False
    try:
        data = json.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return False
    auto_map = data.get('auto_map') if isinstance(data, dict) else None
    if not isinstance(auto_map, dict):
        return False
    return bool(auto_map.get('AutoConfig')) and bool(
        auto_map.get('AutoModelForCausalLM') or auto_map.get('AutoModelForImageTextToText'))


def _ensure_qwen4_transformers_support(model_id: str) -> None:
    """Fail fast with actionable guidance when installed ``transformers`` lacks Qwen4 support."""
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    local_model_type = _read_local_model_type(model_id)
    required_types = (local_model_type, ) if local_model_type in QWEN4_SUPPORTED_MODEL_TYPES else ('qwen4_moe', )
    if any(mt in CONFIG_MAPPING for mt in required_types) or _has_local_auto_map(model_id):
        return

    raise RuntimeError(f"Installed transformers=={transformers.__version__} does not register "
                       f"{list(required_types)} in CONFIG_MAPPING and {model_id!r} does not define local "
                       'config.json auto_map modules. Upgrade to transformers>=5.26.0 with native qwen4_moe / '
                       'qwen4_exp support before running this cookbook.')


def _build_lora_config(
    lora_r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    *,
    enable_ep: bool = ENABLE_EP,
    include_hc_lora: bool = INCLUDE_HC_LORA,
    include_ple_lora: bool = INCLUDE_PLE_LORA,
    target_modules: str | list[str] = LORA_TARGET_MODULES,
) -> LoraConfig:
    """Build a Qwen4-MoE ``LoraConfig`` aligned with vLLM / vLLM-Ascend serving contracts."""
    if lora_r not in ASCEND_SUPPORTED_LORA_RANKS:
        logger.warning(
            'Qwen4-MoE LoRA rank r=%s is outside Ascend supported max_lora_rank values %s; '
            'set r in %s (and max_lora_rank >= r) for vLLM-Ascend rollout.',
            lora_r,
            ASCEND_SUPPORTED_LORA_RANKS,
            ASCEND_SUPPORTED_LORA_RANKS,
        )

    exclude_patterns = [
        _FROZEN_MULTIMODAL_EXCLUDE_PATTERN,
        _FROZEN_INDEXER_EXCLUDE_PATTERN,
        _FROZEN_ROUTER_AND_GATE_EXCLUDE_PATTERN,
        _FROZEN_MTP_EXCLUDE_PATTERN,
    ]
    if not include_hc_lora:
        exclude_patterns.append(_FROZEN_HYPER_CONNECTION_EXCLUDE_PATTERN)
    if not include_ple_lora:
        exclude_patterns.append(_FROZEN_PLE_EXCLUDE_PATTERN)
    exclude_modules = '|'.join(exclude_patterns)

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
    from twinkle.hub import HubOperation
    from twinkle.model import TransformersModel
    from twinkle.preprocessor import SelfCognitionProcessor

    resolved_model_id = (
        MODEL_ID if Path(MODEL_ID).expanduser().exists() else HubOperation.download_model(MODEL_ID, ignore_model=True))
    _ensure_qwen4_transformers_support(resolved_model_id)

    device_mesh = DeviceMesh.from_sizes(
        fsdp_size=FSDP_SIZE,
        dp_size=DP_SIZE,
        ep_size=EP_SIZE,
        device_type=Platform.get_platform().device_prefix(),
    )
    twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)

    config = AutoConfig.from_pretrained(resolved_model_id, trust_remote_code=True)
    text_config = getattr(config, 'text_config', config)
    if hasattr(text_config, 'use_cache'):
        text_config.use_cache = False

    data_slice = range(TRAIN_SAMPLES) if TRAIN_SAMPLES else None
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=data_slice))
    dataset.set_template(
        TEMPLATE_CLS,
        model_id=resolved_model_id,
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
        memory_efficient_init=MEMORY_EFFICIENT_INIT,
        fsdp_config={
            'expert_parallel': {
                'enabled': ENABLE_EP,
                'router_dtype': 'fp32',
                'keep_router_logits': False,
            },
        },
    )
    lora_cfg = _build_lora_config(
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        enable_ep=ENABLE_EP,
        include_hc_lora=INCLUDE_HC_LORA,
        include_ple_lora=INCLUDE_PLE_LORA,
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
        kwargs = {'adapter_name': ADAPTER_NAME} if ADAPTER_NAME else {}
        progress = model.resume_from_checkpoint(
            str(checkpoint_path),
            resume_only_model=RESUME_ONLY_MODEL,
            **kwargs,
        )
        if not IGNORE_DATA_SKIP:
            dataloader.resume_from_checkpoint(progress['consumed_train_samples'])

    logger.info(get_device_placement())
    logger.info(model.get_train_configs())
    logger.info(f"Total steps: {len(dataloader)}, batch_size={BATCH_SIZE}, "
                f"grad_accum={GRADIENT_ACCUMULATION_STEPS}, enable_ep={ENABLE_EP}, "
                f"include_hc_lora={INCLUDE_HC_LORA}, include_ple_lora={INCLUDE_PLE_LORA}, "
                f"output_dir={OUTPUT_DIR}")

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
            logger.info(f"Current is step {cur_step} of {len(dataloader)}, metric: {metric}")

    final_checkpoint = save_checkpoint(model, 'checkpoint-final', dataloader)
    logger.info(f"Saved final adapter to {final_checkpoint}")


if __name__ == '__main__':
    train()

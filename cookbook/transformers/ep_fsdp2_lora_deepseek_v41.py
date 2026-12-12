# Copyright (c) ModelScope Contributors. All rights reserved.
"""EP + FSDP2 + LoRA SFT cookbook for DeepSeek-V4.1 with vLLM-Ascend rollout alignment.

Prerequisites:
    - ``transformers`` with native ``deepseek_v41`` support (for example, upstream
      ``huggingface/transformers`` branch ``add-deepseek-v41`` or a release registering
      ``deepseek_v41`` in ``CONFIG_MAPPING`` / ``MODEL_FOR_CAUSAL_LM_MAPPING_NAMES``),
      or a local checkpoint whose ``config.json`` provides ``auto_map`` entries for
      ``AutoConfig`` and ``AutoModelForCausalLM``.
    - Trainable BF16/FP16 base checkpoint weights (inference-only W8A8/W4A8 quantized
      checkpoints are not directly trainable under native FSDP2).
    - Full-scale DeepSeek-V4.1 checkpoints require multi-node EP + FSDP2 HBM sizing
      beyond a single 8-device node; scale ``WORLD_SIZE`` (``FSDP_SIZE`` / ``EP_SIZE``)
      to match your cluster HBM budget.

Run (adjust ``--nproc-per-node`` / ``--nnodes`` for your cluster):
    torchrun --nproc-per-node=8 cookbook/transformers/ep_fsdp2_lora_deepseek_v41.py

``EXCLUDE_WO_A = True`` is enabled by default because ``transformers`` implements
``o_a_proj`` as ``DeepseekV41GroupedLinear`` (returning ``(..., o_groups, o_lora_rank)``),
which standard PEFT 2D ``Linear`` LoRA cannot wrap without a shape mismatch, and because
vLLM-Ascend serving requires ``n_local_groups == 1`` and ``--fully-sharded-loras`` off
for ``wo_a`` adapters.

Matching vLLM-Ascend serving / ``VLLMEngine`` flags for the resulting 3D fused MoE LoRA:
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve /path/to/DeepSeek-V4.1 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --enable-lora --enable-mixed-moe-lora-format \
        --max-loras 1 --max-lora-rank 8 \
        --lora-modules '{"name":"dsv41-lora","path":"/path/to/checkpoint-final","is_3d_lora_weight":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_fused_mc2":0}'

Notes:
    - Twinkle disables optional Transformers Hub kernels by default. To opt in, install
      a compatible ``kernels`` package and pass ``use_kernels=True`` to ``TransformersModel``.
      On older Twinkle revisions, set ``USE_HUB_KERNELS=NO`` on every node before launch.
    - Keep ``data_parallel_size=1`` when serving routed-expert MoE LoRA on Ascend NPU.
    - Multimodal branches (``vision`` / ``vision_tower`` and ``aligner`` /
      ``multi_modal_projector``) and non-rollout auxiliary blocks (``compressor``,
      ``indexer``, ``ple`` / ``engram``) stay frozen to match vLLM-Ascend LoRA targets.
    - Full 40-layer DeepSeek-V4.1 checkpoints contain two ~183 GiB BF16 Engram/PLE
      embedding tables (``layers.{1,14}.{engram.embed,ple.ngram_embedding}.weight``).
      Native FSDP2 enables row/vocab-sharded ``embedding_parallel='auto'`` by default
      (chunked P2P shard-only loading, zero full-table ``foreach_all_gather`` unshard,
      and startup free-HBM preflight), reducing per-die peak from 183.1 GiB to ~5.72 GiB
      across 32 dies. Override with ``EMBEDDING_PARALLEL=0`` or ``1`` if needed.
    - Use ``--max-lora-rank`` in ``{8, 16, 32, 64}`` (with ``r <= max_lora_rank``).
    - Standard HuggingFace PEFT checkpoints are always saved unchanged. Set
      ``EXPORT_VLLM_ASCEND_KEYS=1`` (writes ``<checkpoint>-vllm-ascend``) or
      ``EXPORT_VLLM_ASCEND_DIR=/path/to/export`` to additionally export a
      non-destructive copy with vLLM-Ascend LLM LoRA key names
      (``model.layers.*.self_attn.{wq_a,wq_b,wkv,wo_b}``).
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import TYPE_CHECKING

import json
from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger
from twinkle.patch.vllm_lora_weights import export_vllm_ascend_lora_checkpoint

if TYPE_CHECKING:
    from twinkle.dataloader import DataLoader
    from twinkle.model import TransformersModel

logger = get_logger()

_DEEPSEEK_V41_MODEL_TYPE = 'deepseek_v41'
ASCEND_SUPPORTED_LORA_RANKS = (8, 16, 32, 64)
MOE_3D_TARGET_PARAMETERS = ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj')
_FROZEN_MULTIMODAL_EXCLUDE_PATTERN = (
    r'(?:^|.*\.)(?:vision|vision_tower|aligner|multi_modal_projector)(?:\..*|$)'
)
_FROZEN_AUXILIARY_EXCLUDE_PATTERN = r'(?:^|.*\.)(?:compressor|indexer|ple|engram)(?:\..*|$)'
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
EMBEDDING_PARALLEL: str | bool = os.environ.get('EMBEDDING_PARALLEL', 'auto')
EXCLUDE_WO_A = True
OUTPUT_DIR = './output_dsv41_lora'
EXPORT_VLLM_ASCEND_DIR: str | None = os.environ.get('EXPORT_VLLM_ASCEND_DIR') or None
EXPORT_VLLM_ASCEND_KEYS: bool = os.environ.get('EXPORT_VLLM_ASCEND_KEYS', '').lower() in ('1', 'true', 'yes')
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


def _has_local_auto_map(model_id: str) -> bool:
    """Return True when *model_id* is a local directory whose config.json defines HF auto_map."""
    config_path = Path(model_id).expanduser() / 'config.json'
    if not config_path.is_file():
        return False
    try:
        config_data = json.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return False
    auto_map = config_data.get('auto_map') if isinstance(config_data, dict) else None
    if not isinstance(auto_map, dict):
        return False
    return bool(auto_map.get('AutoConfig')) and bool(auto_map.get('AutoModelForCausalLM'))


def _ensure_deepseek_v41_transformers_support(model_id: str) -> None:
    """Fail fast with actionable guidance when installed ``transformers`` lacks ``deepseek_v41``."""
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    has_native_support = (
        _DEEPSEEK_V41_MODEL_TYPE in CONFIG_MAPPING
        and _DEEPSEEK_V41_MODEL_TYPE in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    )
    if has_native_support or _has_local_auto_map(model_id):
        return

    raise RuntimeError(
        f'Installed transformers=={transformers.__version__} does not support '
        f'model_type="{_DEEPSEEK_V41_MODEL_TYPE}" (missing from CONFIG_MAPPING / '
        f'MODEL_FOR_CAUSAL_LM_MAPPING_NAMES) and {model_id!r} does not provide local '
        'HuggingFace config.json auto_map entries (AutoConfig + AutoModelForCausalLM). '
        'Upgrade transformers to a release or upstream branch with native deepseek_v41 '
        'support (e.g. huggingface/transformers branch add-deepseek-v41), or supply a '
        'checkpoint with trust_remote_code auto_map modules. Do not alias deepseek_v41 '
        'to deepseek_v4 for FSDP2 training.'
    )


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

    exclude_patterns = [
        _FROZEN_MULTIMODAL_EXCLUDE_PATTERN,
        _FROZEN_AUXILIARY_EXCLUDE_PATTERN,
    ]
    if exclude_wo_a:
        exclude_patterns.append(_WO_A_EXCLUDE_PATTERN)
    exclude_modules = '|'.join(exclude_patterns)

    target_parameters: list[str] | None = list(MOE_3D_TARGET_PARAMETERS) if enable_ep else None
    return LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        exclude_modules=exclude_modules,
        target_parameters=target_parameters,
    )


def _resolve_vllm_ascend_export_dir(
    checkpoint_dir: str | os.PathLike[str],
    *,
    export_dir: str | None = EXPORT_VLLM_ASCEND_DIR,
    export_keys: bool = EXPORT_VLLM_ASCEND_KEYS,
) -> str | None:
    """Return the opt-in vLLM-Ascend LoRA export directory, or ``None`` when disabled."""
    if export_dir:
        return export_dir
    if export_keys:
        return f'{os.fspath(checkpoint_dir)}-vllm-ascend'
    return None


def _is_rank_zero() -> bool:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get('RANK', '0')) == 0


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

    _ensure_deepseek_v41_transformers_support(MODEL_ID)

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
            },
            'embedding_parallel': {
                'enabled': EMBEDDING_PARALLEL,
            },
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

    export_dir = _resolve_vllm_ascend_export_dir(final_checkpoint)
    if export_dir is not None and _is_rank_zero():
        exported_checkpoint = export_vllm_ascend_lora_checkpoint(final_checkpoint, export_dir)
        logger.info(f'Exported vLLM-Ascend LoRA adapter to {exported_checkpoint}')


if __name__ == '__main__':
    train()

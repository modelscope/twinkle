"""Generate a spectral allocation or train one Hybrid LoRA adapter.

Set ``GENERATE_ALLOCATION_ONLY = True`` in the configuration below to analyze the base model and write the
allocation JSON. Without that flag, the script requires an existing allocation
JSON and starts training directly.
"""

import json
import os
from pathlib import Path

from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.model.transformers.hybrid.spectral_allocation import (
    CANDIDATE_TYPES,
    allocate_spectral_modules,
    build_spectral_lora_config,
    build_spectral_param_groups,
    compute_spectral_scores,
    resolve_spectral_config_path,
    select_spectral_targets,
)
from twinkle.preprocessor import SelfCognitionProcessor

logger = get_logger()

# Cookbook configuration.
SPECTRAL_CONFIG = './output/spectral_hybrid_lora/config.json'
OUTPUT_DIR = './output/spectral_hybrid_lora'
LORA_R = 64
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
SPECTRAL_R = 64
SPECTRAL_ALPHA = 128
SPECTRAL_FFT_RATIO = 0.3
SPECTRAL_EPSILON = 1e-12
LORA_TARGET_MODULES = None
MEMORY_EFFICIENT_INIT = False
MODEL_ID = 'ms://Qwen/Qwen3.5-9B'
LOG_INTERVAL = 1
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MAX_LENGTH = 8192
TRUNCATION_STRATEGY = 'raise'
ENABLE_THINKING = True
MODEL_NAME = 'twinkle模型'
MODEL_AUTHOR = 'ModelScope社区'
TRAIN_SAMPLES = 1000
BATCH_SIZE = 16
ADAPTER_NAME = 'default'
GRADIENT_ACCUMULATION_STEPS = 4
SPECTRAL_LR_LORA = 2.5e-05
SPECTRAL_LR_FFT = 1e-06
WEIGHT_DECAY = 0.01
OPTIMIZER_CLS = 'AdamW'
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 10
GENERATE_ALLOCATION_ONLY = False
FSDP_SIZE = 4
DP_SIZE = 1
MODE = 'local'
SPECTRAL_CACHE_DIR = Path(OUTPUT_DIR) / 'spectral-spectrum-cache'


def allocation_path() -> Path:
    """Return the configured allocation path, or the default output path."""
    path, _ = resolve_spectral_config_path(
        SPECTRAL_CONFIG,
        Path(OUTPUT_DIR),
    )
    return path


def load_allocation(path: Path) -> LoraConfig:
    """Load an existing allocation as a PEFT Hybrid LoRA config."""
    if not path.is_file():
        raise FileNotFoundError(f'Hybrid LoRA allocation does not exist: {path}. '
                                'Run this script with GENERATE_ALLOCATION_ONLY = True first.')

    with path.open(encoding='utf-8') as handle:
        raw_config = json.load(handle)
    if not isinstance(raw_config, dict):
        raise ValueError('Hybrid LoRA allocation JSON must contain an object.')
    if raw_config.get('method') not in (None, 'spectral_hybrid_lora'):
        raise ValueError(f'Unsupported allocation method: {raw_config.get("method")!r}.')

    def module_list(primary_key: str, peft_key: str):
        value = raw_config.get(primary_key, raw_config.get(peft_key))
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple, set)) or not all(isinstance(item, str) for item in value):
            raise ValueError(f'Hybrid LoRA allocation {primary_key} must be a list of module names.')
        return sorted(set(value))

    s_fft = module_list('s_fft', 'modules_to_save')
    s_lora = module_list('s_lora', 'target_modules')
    overlap = set(s_fft) & set(s_lora)
    if overlap:
        raise ValueError(f'Hybrid LoRA modules cannot be both FFT and LoRA: {sorted(overlap)}.')

    r = int(raw_config.get('r', LORA_R))
    lora_alpha = int(raw_config.get('lora_alpha', LORA_ALPHA))
    lora_dropout = float(raw_config.get('lora_dropout', LORA_DROPOUT))
    return build_spectral_lora_config(
        s_lora=s_lora,
        s_fft=s_fft,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )


def generate_allocation(path: Path) -> None:
    """Analyze the base model and write the spectral allocation JSON."""
    if Platform.get_world_size() != 1:
        raise ValueError('Allocation generation only supports one process. Use --nproc_per_node=1.')

    r = int(SPECTRAL_R)
    lora_alpha = int(SPECTRAL_ALPHA)
    fft_ratio = float(SPECTRAL_FFT_RATIO)
    epsilon = float(SPECTRAL_EPSILON)
    target_modules = LORA_TARGET_MODULES or list(CANDIDATE_TYPES.values())
    if MEMORY_EFFICIENT_INIT:
        raise ValueError('Allocation generation requires materialized weights; disable memory_efficient_init.')

    logger.info(f'Loading the base model to generate Hybrid LoRA allocation '
                f'(rank={r}, FFT budget={fft_ratio:.1%})')
    model = TransformersModel(model_id=MODEL_ID)

    target_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
    )
    targets = select_spectral_targets(model.model, target_config)
    param_counts = {name: module.weight.numel() for name, module in targets.items()}
    cache_dir = Path(
        SPECTRAL_CACHE_DIR).expanduser()
    scores = compute_spectral_scores(
        model.model,
        target_config,
        r=r,
        cache_dir=cache_dir,
        cache_key=str(MODEL_ID),
        epsilon=epsilon,
        log_interval=LOG_INTERVAL,
        broadcast=False,
    )

    s_fft, s_lora = allocate_spectral_modules(scores, param_counts, fft_ratio=fft_ratio)
    fft_params = sum(param_counts[name] for name in s_fft)
    total_params = sum(param_counts.values())
    realized_fft_ratio = fft_params / total_params
    config = {
        'method': 'spectral_hybrid_lora',
        'model_id': MODEL_ID,
        's_fft': s_fft,
        's_lora': s_lora,
        'r': r,
        'lora_alpha': lora_alpha,
        'lora_dropout': 0.0,
        'fft_ratio': fft_ratio,
        'realized_fft_param_ratio': realized_fft_ratio,
        'spectral_epsilon': epsilon,
        'metrics': {
            name: {
                **scores.metrics[name],
                'score': scores[name],
            }
            for name in sorted(scores)
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f'{path.suffix}.tmp')
    with temporary_path.open('w', encoding='utf-8') as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(temporary_path, path)
    logger.info(f'Hybrid LoRA allocation written to {path}: '
                f'{len(s_fft)} FFT modules, {len(s_lora)} LoRA modules '
                f'({realized_fft_ratio:.1%} of candidate parameters use FFT)')


def build_dataset(train_samples: int) -> Dataset:
    dataset_id = DATASET_ID or 'ms://swift/self-cognition'
    dataset = Dataset(dataset_meta=DatasetMeta(dataset_id, data_slice=range(train_samples)))
    dataset.set_template(
        TEMPLATE_CLS,
        model_id=MODEL_ID,
        max_length=MAX_LENGTH,
        truncation_strategy=TRUNCATION_STRATEGY,
        enable_thinking=ENABLE_THINKING,
    )
    if dataset_id == 'ms://swift/self-cognition':
        dataset.map(SelfCognitionProcessor(
            MODEL_NAME,
            MODEL_AUTHOR,
        ))
    dataset.encode(num_proc=8, load_from_cache_file=True)
    return dataset


def train(path: Path) -> None:
    """Load an existing allocation and train one Hybrid LoRA adapter."""
    hybrid_config = load_allocation(path)
    logger.info(f'Using Hybrid LoRA allocation {path} '
                f'({len(hybrid_config.modules_to_save)} FFT modules, '
                f'{len(hybrid_config.target_modules)} LoRA modules)')

    train_samples = TRAIN_SAMPLES or 1000
    dataset = build_dataset(train_samples)
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    model = TransformersModel(model_id=MODEL_ID)
    model.add_adapter_to_model(
        ADAPTER_NAME,
        hybrid_config,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    )
    param_groups = build_spectral_param_groups(
        model.strategy.unwrap_model(model.model),
        lr_lora=float(SPECTRAL_LR_LORA),
        lr_fft=float(SPECTRAL_LR_FFT),
        weight_decay=WEIGHT_DECAY,
        adapter_name=ADAPTER_NAME,
    )
    model.set_optimizer(optimizer_cls=OPTIMIZER_CLS, params=param_groups)
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS,
        num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader),
    )

    logger.info(get_device_placement())
    logger.info(model.get_train_configs())
    optimizer_group = model.optimizer_group[ADAPTER_NAME]
    for batch in dataloader:
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step()
        cur_step = optimizer_group.cur_step
        if cur_step % LOG_INTERVAL == 0:
            logger.info(f'step {cur_step}/{len(dataloader)}, '
                        f'metric: {model.calculate_metric(is_training=True)}')

    model.save(
        'last-checkpoint',
        output_dir=OUTPUT_DIR,
        adapter_name=ADAPTER_NAME,
        save_optimizer=True,
        consumed_train_samples=dataloader.get_state()['consumed_train_samples'],
    )


def main() -> None:
    generate_only = bool(GENERATE_ALLOCATION_ONLY)
    if generate_only:
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            raise ValueError('Allocation generation only supports one process. Use --nproc_per_node=1.')
        device_mesh = DeviceMesh.from_sizes(world_size=1, dp_size=1)
    else:
        device_mesh = DeviceMesh.from_sizes(fsdp_size=FSDP_SIZE, dp_size=DP_SIZE)
    twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)

    path = allocation_path()
    if generate_only:
        generate_allocation(path)
    else:
        train(path)


if __name__ == '__main__':
    main()

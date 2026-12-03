from functools import partial
import os
from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle.utils.framework import Torch
from twinkle.kernel import kernelize

logger = get_logger()

# Cookbook configuration.
DP_SIZE = 2
FSDP_SIZE = 2
ULYSSES_SIZE = 2
MODE = 'local'
LAZY_COLLECT = True
EVAL_SAMPLES = None
BATCH_SIZE = 4
ADAPTER_NAME = 'default'
TRAIN_SAMPLES = 500
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
MAX_LENGTH = 8192
TRUNCATION_STRATEGY = 'raise'
MODEL_NAME = 'twinkle模型'
MODEL_AUTHOR = 'twinkle团队'
STRATEGY = 'accelerate'
ENABLE_LIGER = False
ENABLE_FUSED_CE = True
LORA_CONFIG = {'target_modules': 'all-linear', 'r': 8, 'lora_alpha': 32, 'lora_dropout': 0.05}
GRADIENT_ACCUMULATION_STEPS = 2
OPTIMIZER_CLS = 'AdamW'
LEARNING_RATE = 0.0001
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 0
LOG_INTERVAL = 10

# FSDP + sequence-parallel validation over 4 GPUs: dp=2, fsdp=2.
# In Transformers route, ulysses_size is the total sequence-parallel degree.
device_mesh = DeviceMesh.from_sizes(
    dp_size=DP_SIZE,
    fsdp_size=FSDP_SIZE,
    ulysses_size=ULYSSES_SIZE,
)

twinkle.initialize(
    mode=MODE,
    global_device_mesh=device_mesh,
    lazy_collect=LAZY_COLLECT,
)


def eval(model):
    eval_samples = EVAL_SAMPLES or 100
    dataloader = DataLoader(
        dataset=partial(create_dataset, data_slice=range(eval_samples)),
        batch_size=BATCH_SIZE,
        device_mesh=device_mesh,
    )
    for _, batch in enumerate(dataloader):
        model.forward_only(inputs=batch, adapter_name=ADAPTER_NAME)
        model.calculate_loss(adapter_name=ADAPTER_NAME)
    return model.calculate_metric(is_training=False, adapter_name=ADAPTER_NAME)


def create_dataset(data_slice=None):
    train_samples = TRAIN_SAMPLES or 500
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=data_slice or range(train_samples)))
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID,
                         max_length=MAX_LENGTH,
                         truncation_strategy=TRUNCATION_STRATEGY)
    dataset.map(SelfCognitionProcessor(
        MODEL_NAME,
        MODEL_AUTHOR,
    ))
    dataset.encode(batched=True)
    return dataset


def train():
    dataloader = DataLoader(
        dataset=partial(create_dataset, data_slice=None),
        batch_size=BATCH_SIZE,
        device_mesh=device_mesh,
    )

    model = TransformersModel(
        model_id=MODEL_ID,
        device_mesh=device_mesh,
        strategy=STRATEGY,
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
    lora_config = LoraConfig(**LORA_CONFIG)
    model.add_adapter_to_model(ADAPTER_NAME, lora_config,
                               gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
    model.set_optimizer(OPTIMIZER_CLS, lr=LEARNING_RATE,
                        adapter_name=ADAPTER_NAME)
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS,
        num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader),
        adapter_name=ADAPTER_NAME,
    )

    if _use_fused_ce:
        model.set_loss('LigerFusedLinearCrossEntropyLoss', adapter_name=ADAPTER_NAME,
                       reduction='sum')

    logger.info(model.get_train_configs(adapter_name=ADAPTER_NAME))
    logger.info(f'Total steps: {len(dataloader)}')

    if _use_fused_ce:
        import torch
        import torch.distributed as _dist
        if _dist.is_available() and _dist.is_initialized():
            _dist.barrier()
        if Torch.is_npu_available():
            torch.npu.synchronize()
        if Torch.is_gpu_available():
            torch.cuda.synchronize()

    for step, batch in enumerate(dataloader):
        model.forward_backward(inputs=batch, adapter_name=ADAPTER_NAME)
        model.clip_grad_and_step(adapter_name=ADAPTER_NAME)
        if step % LOG_INTERVAL == 0:
            metric = model.calculate_metric(is_training=True, adapter_name=ADAPTER_NAME)
            logger.info(f'Current is step {step} of {len(dataloader)}, metric: {metric}')
    model.save('last-checkpoint', interval=1)


if __name__ == '__main__':
    train()

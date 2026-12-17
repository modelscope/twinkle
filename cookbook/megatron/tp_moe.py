from peft import LoraConfig
from tqdm import tqdm

import twinkle
from twinkle import DeviceMesh, Platform, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import MegatronModel
from twinkle.preprocessor import SelfCognitionProcessor

logger = get_logger()

# Cookbook configuration.
DP_SIZE = 2
TP_SIZE = 2
PP_SIZE = 2
EP_SIZE = 2
SEQUENCE_PARALLEL = True
MODE = 'local'
EVAL_SAMPLES = None
DATASET_ID = 'ms://swift/self-cognition'
TEMPLATE_CLS = 'Qwen3_5Template'
MODEL_ID = 'ms://Qwen/Qwen3.5-30B-A3B'
MODEL_NAME = 'twinkle大模型'
MODEL_AUTHOR = 'ModelScope社区'
BATCH_SIZE = 8
TRAIN_SAMPLES = 1000
LORA_CONFIG = {'target_modules': 'all-linear', 'r': 8, 'lora_alpha': 32, 'lora_dropout': 0.05}
ADAPTER_NAME = 'default'
LEARNING_RATE = 0.0001
NUM_WARMUP_STEPS = 0
EVAL_INTERVAL = 20
LOG_INTERVAL = 10

# Construct a device_mesh, tp=pp=ep=dp=2
device_mesh = DeviceMesh.from_sizes(
    dp_size=DP_SIZE, tp_size=TP_SIZE,
    pp_size=PP_SIZE, ep_size=EP_SIZE,
    sequence_parallel=SEQUENCE_PARALLEL,
)
# use torchrun mode
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)


def eval(model):
    # Eval samples
    eval_samples = EVAL_SAMPLES or 100
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(eval_samples)))
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID)
    dataset.map(SelfCognitionProcessor(
        MODEL_NAME,
        MODEL_AUTHOR,
    ))
    dataset.encode()
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    for step, batch in tqdm(enumerate(dataloader)):
        model.forward_only(inputs=batch)
    metrics = model.calculate_metric(is_training=False)
    return metrics


def train():
    # Training samples
    train_samples = TRAIN_SAMPLES or 1000
    dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(train_samples)))
    # Set template to prepare encoding
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID)
    # Preprocess the dataset to standard format
    dataset.map(SelfCognitionProcessor(
        MODEL_NAME,
        MODEL_AUTHOR,
    ))
    # Encode dataset
    dataset.encode()
    # Global batch size
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    # Use a MegatronModel
    model = MegatronModel(model_id=MODEL_ID)

    lora_config = LoraConfig(**LORA_CONFIG)

    # Add a lora to model, with name from args
    # Comment this to use full-parameter training
    model.add_adapter_to_model(ADAPTER_NAME, lora_config)
    # Add Optimizer
    model.set_optimizer(optimizer_cls='default', lr=LEARNING_RATE)
    # Add LRScheduler
    model.set_lr_scheduler(scheduler_cls='default', lr_warmup_steps=NUM_WARMUP_STEPS,
                           lr_decay_steps=len(dataloader))
    logger.info(get_device_placement())
    # Print the training config
    logger.info(model.get_train_configs())
    logger.info(f'Total steps: {len(dataloader)}')
    loss_metric = 99.0
    eval_interval = EVAL_INTERVAL or 20
    for step, batch in enumerate(dataloader):
        # Do forward and backward
        model.forward_backward(inputs=batch)
        # Step
        model.clip_grad_and_step()
        if step % LOG_INTERVAL == 0:
            # Print metric
            metric = model.calculate_metric(is_training=True)
            logger.info(f'Current is step {step} of {len(dataloader)}, metric: {metric}')
        if step > 0 and step % eval_interval == 0:
            metrics = eval(model)
            logger.info(f'Eval metric: {metrics}')
            metrics['step'] = step
            if loss_metric > float(metrics['loss']):
                model.save(f'checkpoint-{step}')
                loss_metric = float(metrics['loss'])
    model.save('last-checkpoint', merge_lora=True)


if __name__ == '__main__':
    train()

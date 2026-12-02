from peft import LoraConfig
from tqdm import tqdm

import twinkle
from twinkle import DeviceMesh, get_device_placement, get_logger
from twinkle.data_format import Trajectory, Message
from twinkle.dataloader import DataLoader
from twinkle.dataset import LazyDataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import Preprocessor

logger = get_logger()

# Cookbook configuration.
FSDP_SIZE = None
DP_SIZE = 2
MODE = 'local'
EVAL_SAMPLES = 100
DATASET_ID = 'ms://AI-ModelScope/LaTeX_OCR'
TEMPLATE_CLS = 'Qwen2_5VLTemplate'
MODEL_ID = 'ms://Qwen/Qwen2.5-VL-3B-Instruct'
BATCH_SIZE = 2
TRAIN_SAMPLES = 2000
MAX_LENGTH = 8192
MODEL_CLS = None
LORA_CONFIG = {'target_modules': 'all-linear', 'r': 8, 'lora_alpha': 32, 'lora_dropout': 0.05}
ADAPTER_NAME = 'default'
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER_CLS = 'AdamW'
LEARNING_RATE = 0.0001
SCHEDULER_CLS = 'CosineWarmupScheduler'
NUM_WARMUP_STEPS = 0
EVAL_INTERVAL = 200
LOG_INTERVAL = 10

# Construct a device_mesh
device_mesh = DeviceMesh.from_sizes(fsdp_size=FSDP_SIZE, dp_size=DP_SIZE)
# use torchrun mode
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)


class LatexOCRProcessor(Preprocessor):

    def __call__(self, rows):
        rows = self.map_col_to_row(rows)
        rows = [self.preprocess(row) for row in rows]
        rows = self.map_row_to_col(rows)
        return rows

    def preprocess(self, row) -> Trajectory:
        return Trajectory(
            messages=[
                Message(role='user', content='<image>Using LaTeX to perform OCR on the image.', images=[row['image']]),
                Message(role='assistant', content=row['text']),
            ]
        )


def eval(model):
    # Eval samples
    eval_samples = EVAL_SAMPLES or 100
    dataset = LazyDataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(eval_samples)))
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID)
    dataset.map(LatexOCRProcessor)
    dataset.encode()
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    for step, batch in tqdm(enumerate(dataloader)):
        model.forward_only(inputs=batch)
        model.calculate_loss()
    metrics = model.calculate_metric(is_training=False)
    return metrics


def train():
    # Training samples
    train_samples = TRAIN_SAMPLES or 2000
    dataset = LazyDataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(train_samples)))
    # Set template to prepare encoding
    dataset.set_template(TEMPLATE_CLS, model_id=MODEL_ID, max_length=MAX_LENGTH)
    # Preprocess the dataset to standard format
    dataset.map(LatexOCRProcessor)
    # Encode dataset
    dataset.encode()
    # Global batch size
    dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)
    # Use a TransformersModel
    model = TransformersModel(model_id=MODEL_ID, model_cls=MODEL_CLS)
    model.model._no_split_modules = {'Qwen3_5DecoderLayer'}

    lora_config = LoraConfig(**LORA_CONFIG)

    # Add a lora to model
    model.add_adapter_to_model(ADAPTER_NAME, lora_config,
                               gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)
    # Add Optimizer
    model.set_template(TEMPLATE_CLS, model_id=MODEL_ID)
    model.set_optimizer(optimizer_cls=OPTIMIZER_CLS, lr=LEARNING_RATE)
    # Add LRScheduler
    model.set_lr_scheduler(
        scheduler_cls=SCHEDULER_CLS, num_warmup_steps=NUM_WARMUP_STEPS,
        num_training_steps=len(dataloader))
    logger.info(get_device_placement())
    # Print the training config
    logger.info(model.get_train_configs())
    logger.info(f'Total steps: {len(dataloader)}')
    loss_metric = 99.0
    eval_interval = EVAL_INTERVAL or 200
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
    model.save('last-checkpoint')


if __name__ == '__main__':
    train()

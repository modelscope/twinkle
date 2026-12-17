# Qwen3.5 training best practices

This page uses Qwen3.5-4B as an example to demonstrate the core capabilities of the Twinkle framework: **one codebase built from plugins, from single-GPU training to a Client-Server environment**.

---

## 1. What is Twinkle

Twinkle is a production-oriented LLM training framework. Its core design is easy to understand: **training logic is expressed in Python code, and the run mode is switched through initialization parameters**.

This means:
- A training script written in the lab can run in multiple modes after a one-line change
- Fully open algorithm customization
- No need to maintain several codebases to support different modes such as torchrun, Ray, and HTTP
- Algorithm engineers focus on writing training logic, and the framework handles distributed communication automatically

Twinkle supports both the **Transformers** and **Megatron** backends, as well as **multi-tenant LoRA training**: multiple users share one base model and each trains their own adapter.

---

## 2. Local multi-GPU training

### Scenario

A training scenario with 1 to 8 local GPUs/NPUs. Twinkle is built on native PyTorch interfaces and supports parallel strategies such as FSDP2 and DDP.

### Full code

```python
from peft import LoraConfig
from tqdm import tqdm

import twinkle
from twinkle import DeviceMesh, get_device_placement, get_logger
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor

# Build the device_mesh: fsdp=4, dp=2, 8 GPUs in total
device_mesh = DeviceMesh.from_sizes(fsdp_size=4, dp_size=2)
# Use torchrun mode
twinkle.initialize(mode='local', global_device_mesh=device_mesh)

logger = get_logger()


def eval(model):
    # Validation set: 100 samples
    dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(100)))
    dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B')
    dataset.map(SelfCognitionProcessor('twinkle大模型', 'ModelScope社区'))
    dataset.encode()
    dataloader = DataLoader(dataset=dataset, batch_size=8)
    for step, batch in tqdm(enumerate(dataloader)):
        model.forward_only(inputs=batch)
        model.calculate_loss()
    metrics = model.calculate_metric(is_training=False)
    return metrics


def train():
    # Training set: 1000 samples
    dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(1000)))
    # Set the template to prepare encoding
    dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B')
    # Preprocess the data: replace the placeholders in the self-cognition data
    dataset.map(SelfCognitionProcessor('twinkle大模型', 'ModelScope社区'))
    # Encode the dataset
    dataset.encode()
    # Global batch size = 8, so each of the 8 GPUs processes 1 sample
    dataloader = DataLoader(dataset=dataset, batch_size=8)
    # Load the model
    model = TransformersModel(model_id='ms://Qwen/Qwen3.5-4B')
    model.model._no_split_modules = {'Qwen3_5DecoderLayer'}

    lora_config = LoraConfig(r=8, lora_alpha=32, target_modules='all-linear')

    # Add a LoRA adapter named 'default'
    # Comment this line out to switch to full-parameter training
    model.add_adapter_to_model('default', lora_config, gradient_accumulation_steps=2)
    # Configure the optimizer for the LoRA adapter
    model.set_optimizer(optimizer_cls='AdamW', lr=1e-4)
    # Configure the learning rate scheduler
    model.set_lr_scheduler(
        scheduler_cls='CosineWarmupScheduler', num_warmup_steps=5, num_training_steps=len(dataloader))
    logger.info(get_device_placement())
    # Print the training config
    logger.info(model.get_train_configs())
    logger.info(f'Total steps: {len(dataloader)}')
    loss_metric = 99.0
    # LoRA training: about 8G * 8 of GPU memory
    # Full-parameter training: about 18G * 8 of GPU memory
    for step, batch in enumerate(dataloader):
        # Forward + backward
        model.forward_backward(inputs=batch)
        # Gradient clipping + optimizer step
        model.clip_grad_and_step()
        if step % 20 == 0:
            # Print the training metric
            metric = model.calculate_metric(is_training=True)
            logger.info(f'Current is step {step} of {len(dataloader)}, metric: {metric}')
        if step > 0 and step % 40 == 0:
            # Evaluate periodically
            metrics = eval(model)
            logger.info(f'Eval metric: {metrics}')
            metrics['step'] = step
            # Save the best checkpoint
            if loss_metric > float(metrics['loss']):
                model.save(f'checkpoint-{step}')
                loss_metric = float(metrics['loss'])
    model.save(f'last-checkpoint')


if __name__ == '__main__':
    train()
```

### Launch command

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 fsdp2.py
```

### Key design notes

**DeviceMesh parallel strategy**

```python
device_mesh = DeviceMesh.from_sizes(fsdp_size=4, dp_size=2)
```

Mixed parallelism with 4-way FSDP sharding + 2-way data parallel. The Qwen3.5-4B weights take about 8GB in bf16. In LoRA mode the per-GPU memory footprint is about 8GB, and about 18GB for full-parameter training. It runs smoothly on 8 A100/H100 GPUs.

**Gradient accumulation**

```python
model.add_adapter_to_model('default', lora_config, gradient_accumulation_steps=2)
```

`gradient_accumulation_steps=2` updates the parameters once every 2 micro-batches, which is equivalent to doubling the batch size. This is useful when GPU memory is limited but you want a larger batch.

**Exposed algorithm steps**

All key training steps (forward, backward, gradient clipping, checkpoint saving) are written directly in the main loop, so developers have full control over the training process. The underlying distributed communication is handled by Twinkle infra, and switching between Ray and torchrun does not affect the main loop.

For complex algorithms, this matters even more.

### RL training: reinforcement learning in Ray mode

Twinkle supports several RL algorithms, including GRPO, RLOO, and GSPO. This section uses GRPO (Group Relative Policy Optimization), the core RL algorithm used in DeepSeek-R1, as an example to show how to complete RL training in Ray mode.

Unlike PPO, GRPO does not need a separately trained value model. It estimates the advantage function from the relative rewards of the samples within a group, which simplifies the training flow and reduces GPU memory overhead. Twinkle's Ray mode is a good fit for RL algorithms of this kind, which need **the model and the sampler deployed separately**. In the example below, we use 4 GPUs for model training and another 4 GPUs for vLLM sampling, with the two coordinated through a Ray cluster:

```python
from typing import List, Dict, Any
from peft import LoraConfig
import twinkle
from twinkle import DeviceMesh, DeviceGroup, get_device_placement, get_logger
from twinkle.advantage import GRPOAdvantage
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.reward import GSM8KAccuracyReward, GSM8KFormatReward
from twinkle.sampler import vLLMSampler
from twinkle.template import Template
from twinkle.metric import CompletionRewardMetric
from twinkle.preprocessor.llm import GSM8KProcessor

logger = get_logger()

MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
MODEL_GPUS = 4      # 4 GPUs for model training
SAMPLER_GPUS = 4    # 4 GPUs for vLLM sampling
NUM_GPUS = MODEL_GPUS + SAMPLER_GPUS

NUM_GENERATIONS = 8     # 8 samples per group
MAX_NEW_TOKENS = 4096
LEARNING_RATE = 1e-5
MAX_STEPS = 200
BATCH_SIZE = 16
MINI_BATCH_SIZE = 16
MICRO_BATCH_SIZE = 2
ADAPTER_NAME = 'default'

def create_gsm8k_dataset():
    dataset = Dataset(DatasetMeta('ms://modelscope/gsm8k', subset_name='main', split='train'))
    dataset.set_template('Qwen3_5Template', model_id=MODEL_ID, max_length=2048)
    dataset.map(GSM8KProcessor())
    dataset.encode(add_generation_prompt=True)
    return dataset

def compute_rewards(trajectories: List[Dict[str, Any]]):
    accuracy_reward_fn = GSM8KAccuracyReward()
    format_reward_fn = GSM8KFormatReward()
    accuracy_rewards = accuracy_reward_fn(trajectories)
    format_rewards = format_reward_fn(trajectories)
    total_rewards = [a + f for a, f in zip(accuracy_rewards, format_rewards)]
    return total_rewards, format_rewards, accuracy_rewards

def main():
    # Put the model and the sampler in different GPU groups
    device_groups = [
        DeviceGroup(name='model', ranks=list(range(MODEL_GPUS)), device_type='GPU'),
        DeviceGroup(name='sampler', ranks=list(range(MODEL_GPUS, NUM_GPUS)), device_type='GPU'),
    ]
    model_mesh = DeviceMesh.from_sizes(world_size=MODEL_GPUS, dp_size=MODEL_GPUS)
    sampler_mesh = DeviceMesh.from_sizes(world_size=SAMPLER_GPUS, dp_size=SAMPLER_GPUS)

    # Initialize in Ray mode
    twinkle.initialize(mode='ray', nproc_per_node=NUM_GPUS, groups=device_groups, lazy_collect=False)

    lora_config = LoraConfig(target_modules='all-linear', r=32, lora_alpha=64, lora_dropout=0.05)

    # Deploy the model on the 'model' group
    model = TransformersModel(model_id=MODEL_ID, device_mesh=model_mesh, remote_group='model')
    model.add_adapter_to_model(ADAPTER_NAME, lora_config, gradient_accumulation_steps=1)
    model.set_optimizer('AdamW', lr=LEARNING_RATE)
    model.set_lr_scheduler('CosineAnnealingLR', T_max=MAX_STEPS, eta_min=0)
    model.set_loss('GRPOLoss', epsilon=0.2)
    model.set_processor(InputProcessor)
    model.set_template('Qwen3_5Template', model_id=MODEL_ID)

    # Deploy the sampler on the 'sampler' group
    sampler = vLLMSampler(
        model_id=MODEL_ID,
        engine_args={
            'gpu_memory_utilization': 0.8,
            'max_model_len': 4096,
            'max_lora_rank': 32,
            'enable_lora': False,
        },
        device_mesh=sampler_mesh,
        remote_group='sampler',
    )
    sampler.set_template('Qwen3_5Template', model_id=MODEL_ID)

    ckpt_manager = CheckpointEngineManager(model=model, sampler=sampler)

    dataloader = DataLoader(
        dataset=create_gsm8k_dataset,
        batch_size=BATCH_SIZE,
        min_batch_size=BATCH_SIZE,
        device_mesh=model_mesh,
        remote_group='model',
    )

    advantage_fn = GRPOAdvantage()
    metrics = CompletionRewardMetric()
    sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS, num_samples=1, logprobs=1)

    optim_step = 0
    logger.info(get_device_placement())

    for batch in dataloader:
        if optim_step >= MAX_STEPS:
            break
        metrics.reset()
        global_prompts = batch if isinstance(batch, list) else [batch]

        # Sync the weights to the sampler
        ckpt_manager.sync_weights(merge_and_sync=True)
        sampler.reset_prefix_cache()

        # Group sampling: NUM_GENERATIONS results per prompt
        sample_responses = sampler.sample(
            global_prompts * NUM_GENERATIONS,
            sampling_params,
        )

        all_input_data = []
        all_old_logps = []
        all_completion_lengths = []

        for sample_response in sample_responses:
            for sequence in sample_response.sequences:
                all_input_data.append(sequence.new_input_feature)
                all_old_logps.append([logprob[0][1] for logprob in sequence.logprobs])
                all_completion_lengths.append(len(sequence.tokens))

        # Compute rewards
        total_rewards, format_rewards, accuracy_rewards = compute_rewards(all_input_data)
        metrics.accumulate(
            completion_lengths=all_completion_lengths,
            rewards={
                'total': total_rewards,
                'format': format_rewards,
                'accuracy': accuracy_rewards,
            },
        )

        # GRPO advantage estimation: normalized within the group
        advantages = advantage_fn(total_rewards, num_generations=NUM_GENERATIONS, scale='group').tolist()

        # Mini-batch training
        total_completions = len(all_input_data)
        for mb_start in range(0, total_completions, MINI_BATCH_SIZE):
            mb_end = min(mb_start + MINI_BATCH_SIZE, total_completions)
            mb_inputs = all_input_data[mb_start:mb_end]
            mb_old_logps = all_old_logps[mb_start:mb_end]
            mb_advantages = advantages[mb_start:mb_end]

            model.forward_backward(
                inputs=mb_inputs,
                old_logps=mb_old_logps,
                advantages=mb_advantages,
                micro_batch_size=MICRO_BATCH_SIZE,
            )
            model.clip_grad_and_step()
            optim_step += 1

            if optim_step >= MAX_STEPS:
                break
            log_dict = metrics.calculate()
            log_dict.update(model.calculate_metric(is_training=True))
            metrics.reset()
            logger.info(f'[Step {optim_step}/{MAX_STEPS}] {log_dict}')

    logger.info(f'Training completed. optim_steps={optim_step}')
    model.save('grpo-gsm8k-checkpoint')

if __name__ == '__main__':
    main()
```

Because this runs on a Ray cluster, launching it only takes:

```shell
python train.py
```

**Key design points of GRPO training:**

1. **Separate model and sampler**: `DeviceGroup` splits the 8 GPUs into two groups. Training and sampling do not interfere with each other, and the sampling flow can make full use of the high throughput of vLLM

2. **Group sampling strategy**: `global_prompts * NUM_GENERATIONS` samples multiple results for each question and estimates the advantage from the relative rewards within the group. No separately trained value model is needed

3. **Weight sync**: `ckpt_manager.sync_weights()` syncs the training model weights to vLLM before each sampling round, so sampling always uses the latest policy

4. **Exposed algorithm components**: `GRPOAdvantage` and `GRPOLoss` are registered directly on the model and can be replaced with other RL algorithm components without changing any other code

The core value of this style is that the whole RL training flow (sampling, reward computation, advantage estimation, gradient update) is laid out in a visible Python main loop, with no hidden magic. The difference between RL algorithms often comes down to swapping a few components.

---

## 3. Remote training: Client-Server architecture

When compute resources and service consumers are separated, for example an in-house training and inference platform or a Serverless training service from a cloud provider, training capability needs to be exposed as an API.

Twinkle supports two client access methods:
- **Twinkle Client**: identical to the local training API, suited to scenarios that need fine-grained control
- **Tinker Client**: compatible with the [Tinker](https://github.com/thinking-machines-lab/tinker) ecosystem, with a simpler calling convention

The server keeps only one copy of the base model, and multiple clients can train their own LoRA adapters in parallel.

### 3.1 Twinkle Client: fine-grained control

Twinkle Client provides an API that is almost identical to local training, suited to scenarios that need fine-grained control of the training flow.

```python
import dotenv
dotenv.load_dotenv('.env')

from peft import LoraConfig

from twinkle import get_logger
from twinkle.dataset import DatasetMeta
from twinkle_client import init_twinkle_client
from twinkle_client.dataloader import DataLoader
from twinkle_client.dataset import Dataset
from twinkle_client.model import MultiLoraTransformersModel

logger = get_logger()

# Initialize the Twinkle client
client = init_twinkle_client(base_url='http://127.0.0.1:8000', api_key='EMPTY_TOKEN')

# Query existing training runs and checkpoints
runs = client.list_training_runs()
resume_path = None
for run in runs:
    logger.info(run.model_dump_json(indent=2))
    checkpoints = client.list_checkpoints(run.training_run_id)
    for checkpoint in checkpoints:
        logger.info(checkpoint.model_dump_json(indent=2))
        # To resume training, uncomment the line below
        # resume_path = checkpoint.twinkle_path


def train():
    # Prepare the dataset
    dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
    dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B', max_length=512)
    dataset.map('SelfCognitionProcessor', init_args={'model_name': 'twinkle模型', 'model_author': 'ModelScope社区'})
    dataset.encode(batched=True)
    dataloader = DataLoader(dataset=dataset, batch_size=4)

    # Configure the model
    model = MultiLoraTransformersModel(model_id='ms://Qwen/Qwen3.5-4B')

    lora_config = LoraConfig(target_modules='all-linear')
    model.add_adapter_to_model('default', lora_config, gradient_accumulation_steps=2)
    model.set_template('Qwen3_5Template')
    model.set_processor('InputProcessor', padding_side='right')
    model.set_loss('CrossEntropyLoss')
    model.set_optimizer('AdamW', lr=1e-4)
    model.set_lr_scheduler('LinearLR')

    # Resume training (if a checkpoint exists)
    if resume_path:
        logger.info(f'Resuming training from {resume_path}')
        model.load(resume_path, load_optimizer=True)

    logger.info(model.get_train_configs())

    for epoch in range(3):
        logger.info(f'Starting epoch {epoch}')
        for step, batch in enumerate(dataloader):
            # Forward + backward
            output = model.forward_backward(inputs=batch)

            if step % 2 == 0:
                logger.info(f'Current is step {step // 2}, loss: {output}')

            model.clip_grad_norm(1.0)
            model.step()
            model.zero_grad()
            model.lr_step()

        # Save a checkpoint
        twinkle_path = model.save(name=f'twinkle-epoch-{epoch}', save_optimizer=True)
        logger.info(f'Saved checkpoint: {twinkle_path}')


if __name__ == '__main__':
    train()
```

**Features of Twinkle Client:**

- The API is identical to local training, with no extra learning cost
- Supports resuming from a checkpoint and checkpoint management
- Components such as LoRA adapters, loss functions, and optimizers can be switched dynamically

### 3.2 Tinker Client: simple and ready to use

Tinker is a lightweight training API. Twinkle fully supports the Tinker client, and a few lines of code are enough to start training. Projects that already have Tinker code can migrate directly to the Twinkle server.

```python
import os
from tinker import types
from tqdm import tqdm

from twinkle_client import init_tinker_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle_client.utils.tinker_datum import input_feature_to_datum

# Initialize the Tinker client (must run before importing ServiceClient)
init_tinker_client()

from tinker import ServiceClient

# Base model (the model currently deployed in the official ModelScope environment)
base_model = 'Qwen/Qwen3.8-27B'
base_url = 'https://www.modelscope.cn/twinkle'


def train():
    # Prepare the dataset
    dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
    dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=256)
    dataset.map(SelfCognitionProcessor('Twinkle模型', 'ModelScope团队'), load_from_cache_file=False)
    dataset.encode(batched=True, load_from_cache_file=False)
    dataloader = DataLoader(dataset=dataset, batch_size=8)

    # Initialize the training client
    service_client = ServiceClient(
        base_url=base_url,
        api_key=os.environ.get('MODELSCOPE_TOKEN')
    )
    training_client = service_client.create_lora_training_client(base_model=base_model, rank=16)

    # Training loop
    for epoch in range(3):
        print(f'Epoch {epoch}')
        for step, batch in tqdm(enumerate(dataloader)):
            # Convert the input format
            input_datum = [input_feature_to_datum(input_feature) for input_feature in batch]

            # Remote forward + backward
            fwdbwd_future = training_client.forward_backward(input_datum, 'cross_entropy')
            # Remote optimizer step
            optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

            # Wait for the results
            fwdbwd_result = fwdbwd_future.result()
            optim_result = optim_future.result()
            print(f'Training Metrics: {optim_result}')

        # Save a checkpoint
        save_future = training_client.save_state(f'twinkle-lora-{epoch}')
        save_result = save_future.result()
        print(f'Saved checkpoint to {save_result.path}')


if __name__ == '__main__':
    train()
```

**Features of Tinker Client:**

- Minimal calling convention, good for getting started quickly
- Fully compatible with the Tinker ecosystem, so existing code can migrate as is
- Supports the official ModelScope training environment (see below)

### 3.3 Official ModelScope training environment

Along with open-sourcing the Twinkle framework, the ModelScope community provides a hosted model training service (Training as a Service) on its own compute infrastructure. Developers do not need to prepare GPU resources; they can try Twinkle's training capability for free through API calls.

**How to use it:**

1. Register a ModelScope account: [modelscope.cn](https://www.modelscope.cn/)
2. Get an API Key from the [Token management page](https://www.modelscope.cn/my/access/token)
3. Use the Tinker Client code above and change the endpoint:

```python
base_url = 'https://www.modelscope.cn/twinkle'
base_model = 'Qwen/Qwen3.8-27B'  # the model currently deployed in the official environment
```

---

## 4. How to choose the right training method

| Scenario | Recommended solution | Core advantage |
|------|----------|----------|
| Local experimentation and debugging | Single GPU / torchrun | Code is configuration, high debugging efficiency |
| Large-scale distributed training | torchrun + FSDP2 / Ray | Native parallel performance, production-ready |
| In-house training and inference platform | Twinkle Client + self-hosted server | Multi-tenant isolation, fine-grained control |
| Quick validation of an idea | Tinker Client + official ModelScope environment | No resource preparation, ready to use out of the box |
| Existing Tinker ecosystem | Tinker Client | Migrates as is, ecosystem-compatible |

**Selection advice:**

- If you are an algorithm researcher who adjusts the training flow frequently, start with torchrun mode and consider serving it only after validation is done
- If you are a platform developer who needs to provide training services inside an enterprise, deploy Twinkle Server and offer both Twinkle Client and Tinker Client access methods depending on user habits
- If you just want to try Twinkle's capabilities quickly, use the official ModelScope environment directly and get your first training task running in 5 minutes

Twinkle's design philosophy is **not to make decisions for you, but to give you enough room to choose**. Whether it is large-scale training that pursues maximum performance or API calls that pursue maximum convenience, you can find a suitable solution.


## Full-weight publishing to vLLM in same-device deployments

In same-device deployments on CUDA and Ascend NPU, full-weight sync pairs each vLLM worker with a training worker by physical device UUID. When device IPC is used, the receiver loads weights from the transport bucket's view and marks the bucket as reusable only after the device read completes. Device tensors larger than the bucket size can be mapped directly through IPC; CPU-side initial weights are still copied to the device bucket first. When the NPU runtime does not support device IPC, workers are still paired one by one in the same way, and the transfer falls back to shared-memory buckets. LoRA accumulation loading and cross-device transfers keep their existing tensor ownership rules.

`offload_to_cpu(offload_model=False, offload_optimizer=False)` only frees the caching allocator; it does not move parameters. The optional `gc_min_free_fraction` lets same-device callers specify the fraction of free GPU memory to keep: each call collects young-generation cyclic references, and a full collection runs on the first call, every 16 calls, and whenever free CUDA memory falls below the reserved fraction. If the argument is not passed, a full collection still runs on every call.

# Twinkle Client

Define the data, the training objective, and the evaluation on the client; the Twinkle Server runs the model, updates the weights, and saves checkpoints. Connecting to a service needs an address, a token, and a model name published by the server. The client can run in a CPU environment.

## Initialization

```python
from twinkle_client import init_twinkle_client

# Initialize the client and connect to the Twinkle Server
client = init_twinkle_client(
    base_url='http://127.0.0.1:8000',   # Server address
    api_key='your-api-key'               # Authentication token (can be set through the TWINKLE_SERVER_TOKEN environment variable)
)
```

After initialization, the `client` object (`TwinkleClient`) provides the following management functions:

```python
# Health check
client.health_check()

# List the training runs of the current user
runs = client.list_training_runs(limit=20)

# Get the details of a specific training run
run = client.get_training_run(run_id='xxx')

# List checkpoints
checkpoints = client.list_checkpoints(run_id='xxx')

# Get a checkpoint path (for resuming training)
path = client.get_checkpoint_path(run_id='xxx', checkpoint_id='yyy')

# Get the latest checkpoint path
latest_path = client.get_latest_checkpoint_path(run_id='xxx')
```

## Migrate from local code to remote

Keep data processing and the training loop when you migrate. After initializing the remote client, create a remote model explicitly bound to that client with `client.model(...)`:

```python
# Local training code (original)
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset
from twinkle.model import MultiLoraTransformersModel

# Remote training code (after migration)
# DataLoader and Dataset can come from the local twinkle or the remote twinkle_client
from twinkle.dataloader import DataLoader        # or from twinkle_client.dataloader import DataLoader
from twinkle.dataset import Dataset              # or from twinkle_client.dataset import Dataset
from twinkle_client import init_twinkle_client

client = init_twinkle_client(base_url=base_url, api_key=api_key)
model = client.model(f'ms://{base_model}')
```

`client.model(...)` binds the session and authentication of the current client. Data processing and the training loop can keep using the operations that the model service supports; check the loss, optimizer, scheduler, and resume capabilities before you migrate.

### Multimodal batches

When both peers support it, the remote DataLoader and inline model requests transfer declared multimodal tensors such as `pixel_values` as Base64 bytes with shape and dtype. The remote loader returns these fields as CPU tensors (NumPy arrays without PyTorch, using ml-dtypes to keep bfloat16 at two bytes per element). Pass the batch directly to the model. Use `.tolist()` only if downstream code needs lists.

Older peers use JSON lists. Text, media paths and existing list inputs are unchanged. Each binary tensor is limited to 8 dimensions and 256 MiB before Base64 encoding.

## SFT training example

This example needs a model service with Qwen3.5-4B, LoRA, `CrossEntropyLoss`, and `Adam` enabled.

```python
import dotenv
dotenv.load_dotenv('.env')

from peft import LoraConfig
from twinkle import get_logger
from twinkle.dataset import DatasetMeta
from twinkle_client import init_twinkle_client

# DataLoader and Dataset can come from the local twinkle or the remote twinkle_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset

logger = get_logger()

base_model = 'Qwen/Qwen3.5-4B'
base_url = 'http://localhost:8000'
api_key = 'EMPTY_API_KEY'

# Step 1: Initialize the client
client = init_twinkle_client(base_url=base_url, api_key=api_key)

# List the models supported by the server
print('Available models:')
for item in client.get_server_capabilities().supported_models:
    print('- ' + item.model_name)

# Step 2: Query existing training runs (optional, for resuming training)
runs = client.list_training_runs()
resume_path = None
for run in runs:
    logger.info(run.model_dump_json(indent=2))
    checkpoints = client.list_checkpoints(run.training_run_id)
    for checkpoint in checkpoints:
        logger.info(checkpoint.model_dump_json(indent=2))
        # Uncomment to resume from the checkpoint:
        # resume_path = checkpoint.twinkle_path

# Step 3: Prepare the dataset
# data_slice can limit the amount of data loaded
dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))

# Set the chat template so the data matches the model's input format
dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=512)

# Preprocess the data: replace the placeholders with custom names
dataset.map('SelfCognitionProcessor',
            init_args={'model_name': 'twinkle模型', 'model_author': 'ModelScope社区'})

# Encode the dataset into tokens the model can use
dataset.encode(batched=True)
# For large datasets, num_proc speeds things up with multiple processes:
# dataset.encode(batched=True, num_proc=8)
# With twinkle_client.dataset, encode calls the remote service over HTTP
# with a default timeout of 600 seconds; raise it with the timeout parameter as needed:
# dataset.encode(batched=True, num_proc=8, timeout=3600)

# Create the DataLoader
dataloader = DataLoader(dataset=dataset, batch_size=4)

# Step 4: Create a remote model through the current client and bind it
model = client.model(f'ms://{base_model}')

# Configure LoRA: apply low-rank adapters to all linear layers
lora_config = LoraConfig(target_modules='all-linear')
# gradient_accumulation_steps=2 accumulates the gradients of 2 micro-batches before one optimizer update
model.add_adapter_to_model('default', lora_config, gradient_accumulation_steps=2)

# Set the template, processor, and loss function
model.set_template('Qwen3_5Template')
model.set_processor('InputProcessor', padding_side='right')
model.set_loss('CrossEntropyLoss')

# Set the optimizer for this example
model.set_optimizer('Adam', lr=1e-4)

# Step 5: Resume training (optional)
start_step = 0
if resume_path:
    logger.info(f'Resuming from checkpoint {resume_path}')
    progress = model.resume_from_checkpoint(resume_path)
    dataloader.resume_from_checkpoint(progress['consumed_train_samples'])
    start_step = progress['cur_step']

# Step 6: Training loop
logger.info(model.get_train_configs().model_dump())

for epoch in range(3):
    logger.info(f'Starting epoch {epoch}')
    for cur_step, batch in enumerate(dataloader, start=start_step + 1):
        # Forward + backward
        model.forward_backward(inputs=batch)

        # Gradient clipping + optimizer update (equivalent to calling clip_grad_norm / step / zero_grad / lr_step in turn)
        metric = model.clip_grad_and_step(return_metrics=cur_step % 2 == 0)

        # Print the metric every 2 steps (aligned with gradient_accumulation_steps)
        if metric is not None:
            logger.info(f'Current is step {cur_step} of {len(dataloader)}, metric: {metric.result}')

    # Step 7: Save a checkpoint
    twinkle_path = model.save(
        name=f'twinkle-epoch-{epoch}',
        save_optimizer=True,
        consumed_train_samples=dataloader.get_state()['consumed_train_samples'],
    )
    logger.info(f'Saved checkpoint: {twinkle_path}')

# Step 8: Upload to ModelScope Hub (optional)
# The SDK shows the transfer progress while it waits, and returns the repository ID and the committed revision when done.
# YOUR_USER_NAME = "your_username"
# hub_model_id = f'{YOUR_USER_NAME}/twinkle-self-cognition'
# upload = model.upload_to_hub(
#     checkpoint_dir=twinkle_path,
#     hub_model_id=hub_model_id,
# )
# logger.info(f'Uploaded {upload.repo_id} at {upload.revision}')
```

By default, `clip_grad_and_step()` returns `None` and leaves training metrics available for a separate call. Upgrade the server, SDK and `twinkle-kit` together before opting in. With `return_metrics=True`, the server updates the model and collects training metrics in the same task. You get the same response as `calculate_metric(is_training=True)` and save one request each time you log metrics. If metric collection fails, the update may already have run. Do not submit another step to retry metric collection.

You can pass an `on_progress` callback to show the transferred bytes, the total size, the committed bytes, and the commit status in your own UI. ModelScope updates the progress after a file finishes transferring or a batch is committed. When the Hub deduplicates, the transferred bytes may be smaller than the committed bytes. The server gets the upload dependencies through the `server` install option.

If you need to keep querying after a disconnect, save a unique identifier, such as a UUID, before you call `model.upload_to_hub(..., client_upload_id=upload_id)`. When you reconnect, use the same Twinkle credentials, identifier, checkpoint, and target repository. If the server still holds the task, the SDK keeps waiting or returns the original result. If the task has failed, start the upload with a new identifier.

For the Twinkle Client, the recommended resume workflow is:

1. Get an existing checkpoint path through `client.list_checkpoints(...)` or `client.get_latest_checkpoint_path(...)`.
2. Call `model.resume_from_checkpoint(resume_path)` to restore the weights, optimizer, scheduler, random number state, and training progress metadata.
3. Call `dataloader.resume_from_checkpoint(...)` with `consumed_train_samples` from the returned result to skip the data that has already been trained on.

For a complete example, refer directly to `cookbook/client/twinkle/self_cognition.py`.

## Model service and training capabilities

`client.model(...)` uses a unified HTTP interface. The model name decides which service the request goes to, and the server configuration decides how that service runs. Use `client.get_server_capabilities().supported_models` to see the model catalog. The protocol features and limits currently returned are service-level information; which losses, optimizers, and state recovery a model supports still need to be checked in that service's documentation.

Prefer `forward_backward` for the forward and backward pass, and `forward_only` for standalone scoring. Some services run the training forward and backward pass fused, so the training forward or backward cannot be called separately. Optimizers and schedulers also have different available options. Before you run a tutorial, confirm that the model service provides the required capabilities; then write the training loop according to the objective and the data.

## Learning path for client-side training

Each chapter first answers one training question, then looks at which piece of data in the code decides the update direction. Fix a small set of held-out questions, record the results before and after training, then switch to your own task. For this style, see the OPSD chapter of Agentic-RL-Lab, which puts the method, the runnable steps, the per-checkpoint evaluation, and the limits of the results together. [Agentic-RL-Lab OPSD](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/opsd/readme.md)

| Order | Exercise and model | Training question | What to look at first |
|---|---|---|---|
| 1. SFT | Self-cognition fine-tuning (`cookbook/client/twinkle/self_cognition.py`), Qwen3.5-4B | Given the standard answer, which tokens does the model learn? | Check the labels on the assistant reply and compare the outputs on the same set of questions. |
| 2. DPO (optional) | Preference fine-tuning (`cookbook/client/twinkle/dpo.py`), Qwen3.5-4B | One question has two answers; how do you make the model prefer the better one? | Check the paired responses, then test held-out preference pairs. |
| 3. GRPO | Short-answer math (`cookbook/client/twinkle/short_math_grpo.py`), Qwen3.5-4B | With only a reward on the answer, how do you decide which sampled results deserve reinforcement? | Look at the scores and advantage of a group of replies to the same question, then check accuracy and length. |
| 4. Online distillation | [Short multiplication exercise below](#client-online-distillation), Qwen3.5-0.8B student; the external teacher method uses Qwen3.5-2B | Who is the teacher and what does it see? How do its scores update the student? | Check the tokens the teacher and the student score, then compare the held-out questions. |
| 5. Agentic RL | [Blackjack below](#client-async-grpo), Qwen3.5-4B | Once a training sample becomes a tool-interaction trajectory, where do the reward and the labels land? | First read one trajectory with tool calls, observations, and the final reward, then check the completion rate and the environment reward. |

When you connect these chapters with your own task, let SFT teach the output format or tool calling first, then start reward training from those weights. Keep the same set of held-out questions; when the task changes, verify the answers or the tool results first, then adjust the reward and the model. Each example can run independently.

(client-online-distillation)=
## Introduction to online distillation

`cookbook/client/twinkle/online_distillation.py` demonstrates three methods with short multiplication. Take `17 × 23`: the student first generates its own answer. GKD compares the two distributions over the candidate tokens selected by the external teacher; OPD-RL compares only the logprob of the tokens actually selected; OPSD has the current student read the reference solution, then scores the original answer. The three methods share sampling, updating, publishing, and evaluation. Read `train()` first for the main line, then `distillation_signal()` to see how the signal is built.

Get the address, the token, and a compatible model service from the service administrator. The example uses `distill-student` (Qwen3.5-0.8B). OPD-RL and GKD also need `distill-teacher` (a frozen Qwen3.5-2B). The reference server configuration is at `cookbook/client/server/transformer/distillation.yaml`.

Install the client in the repository root at the same version as this guide, then fill in the address, token, and model name provided by the administrator:

```bash
python -m pip install -e . -e ./twinkle_cs/client
export TWINKLE_SERVER_URL=https://your-twinkle-server
export TWINKLE_SERVER_TOKEN=your-token
python cookbook/client/twinkle/online_distillation.py --method opsd --model distill-student --steps 4
```

OPSD takes the raw reply tokens from the sampling result and hands them to the server for scoring together with the prompt that carries the solution. The reference YAML pins the same template for training and sampling. The client can evaluate directly on the text decoded by the server; it needs only the CPU and the client dependencies.

To run OPD-RL or GKD, you still need the two connection settings above, plus the local student and teacher template files and a matching Swift version:

```bash
python -m pip install 'ms-swift @ git+https://github.com/modelscope/ms-swift.git@e1ac89d24f47cb8fd73a7245dd79df0959aec284' 'qwen-vl-utils>=0.0.14'
export TWINKLE_DISTILL_STUDENT_PATH=/path/to/student-template-assets
export TWINKLE_DISTILL_TEACHER_PATH=/path/to/teacher-template-assets
export TWINKLE_DISTILL_SERVER_STUDENT_PATH=/server/path/to/student-model
python cookbook/client/twinkle/online_distillation.py --method opd-rl --model distill-student --steps 4
```

Change the method to `gkd` to run GKD. By default the teacher selects the 32 most likely tokens at each position, and the probabilities are normalized within those 32 candidates. Use `--gkd-top-k 64` to compare more candidates. Compare the same set of questions under `eval=before` and `eval=after`, and check the number of correct answers and the output length. Four steps are there to learn the workflow. When you compare gains, match the number of training samples and the evaluation setup, and rerun with several seeds.

(client-async-grpo)=
## Client-side async GRPO

The client can train while it samples. After [Twinkle Installation](../Installation.md), pick an example and start it with the steps below:

| Scenario | Example |
|---|---|
| Streaming single-turn math QA (GSM8K) | `cookbook/client/async_rl/client_orchestrated_grpo.py` |
| Tool-based multi-turn Blackjack (StreamingDriver, explicit synchronous training loop) | `cookbook/client/async_rl/streaming_multi_turn_grpo.py` |
| Blackjack in an E2B sandbox (reuses the same training loop) | `cookbook/client/async_rl/e2b_multi_turn_grpo.py` |

### Connect to the service and run the single-turn math task

These two examples need a Qwen3.5-4B service that supports GRPO and sampling, provided by the administrator. The client can reuse the install commands for Blackjack below.

Set the connection information on the client and run from the repository root:

```bash
export TWINKLE_SERVER_URL=https://your-twinkle-server
export TWINKLE_SERVER_TOKEN=your-token
TWINKLE_MAX_STEPS=6 python cookbook/client/twinkle/short_math_grpo.py

# Advanced exercise: overlap sampling and training with StreamingDriver
TWINKLE_MAX_STEPS=6 python cookbook/client/async_rl/client_orchestrated_grpo.py
```

Both examples use GSM8K. The synchronous version suits a first read of the GRPO loop. A correct answer earns 1 point, plus up to 0.25 points of brevity reward. For example, with group rewards of `[1.25, 1, 0, 0]`, the first two have a positive advantage and the last two a negative one. Try setting the brevity reward coefficient to 0, then compare accuracy and output token count on the same held-out questions. The streaming version scores only on whether the answer is correct. While the previous group trains, `StreamingDriver` can keep sampling and scoring. `TWINKLE_MAX_STEPS` in this example limits the number of groups handed to training; a group with identical rewards skips the update.

Offline, both examples can set `TWINKLE_DATASET_ID` to a local data directory and `TWINKLE_TEMPLATE_MODEL_ID` to the tokenizer and template directory that matches the service model.

### Run multi-turn Blackjack GRPO

The model calls `play(hit/stand)`, and the environment returns the hand and the final reward. `MultiTurnRollout` records the tokens actually generated in each turn and their logprob on the trajectory, and `HTTPSampler` sends the sampling request of each turn to the Twinkle service. The synchronous example collects a full group of games before training; the streaming example has `StreamingDriver` schedule complete groups.

Reuse the server address and token above. The default model is `Qwen/Qwen3.5-4B`; use `TWINKLE_MODEL_ID` to specify a model from the service configuration. The client uses the tokenizer and template consistent with the service. When the service model name is an alias, or the client runs offline, set `TWINKLE_TEMPLATE_MODEL_ID` to the corresponding model ID or a local template directory.

Run the recipe in a regular client shell. If you use a server worker container as your client host, prefix the Python command with `env -u WORKER_NAME -u RAY_ADDRESS TWINKLE_MODE=local`. The client then prepares its own batches and sends training and sampling requests to `TWINKLE_SERVER_URL`.

First install the common client dependencies in the repository root. Running the E2B version needs this step too.

```bash
python -m pip install -e . -e ./twinkle_cs/client
python -m pip install python-dotenv \
  'ms-swift @ git+https://github.com/modelscope/ms-swift.git@e1ac89d24f47cb8fd73a7245dd79df0959aec284'
```

The synchronous version and the OpenEnv streaming version also need the local game environment.

```bash
pip install 'openenv==0.11.0' 'open_spiel==2.0.2'
pip install 'openenv-openspiel-env @ git+https://github.com/huggingface/OpenEnv.git@9c6376390489f28e0e545cf74a277064e7edd52f#subdirectory=envs/openspiel_env'

# Run one of the following from the repository root
python -m cookbook.client.twinkle.multi_turn_rollout
python cookbook/client/async_rl/streaming_multi_turn_grpo.py
```

Games in the same group start from the same dealing seed and each keeps its own state. Only groups where every game reached the end are used, and a group where all games score the same skips the update. `train_batch()` shows the advantage computation, the backward pass, the parameter update, and the LoRA publishing. At the end, check `completed_groups`, `optimizer_updates`, and `latest_lora`. If the number of updates is 0, `latest_lora` points at the initial policy.

### Run the same task in an E2B sandbox

After installing the common client dependencies above, set `E2B_API_KEY` in `.env`. With the official E2B service, leave the endpoint override empty.

```bash
pip install -e '.[e2b]' -e ./twinkle_cs/client
python cookbook/client/async_rl/e2b_multi_turn_grpo.py
```

This entry point reuses the streaming training loop, and each trajectory has its own sandbox. Dealing and rewards are computed inside the sandbox through OpenSpiel; the client only uploads the game program. The default is the `base` template, which needs `open_spiel==2.0.2` installed in the sandbox. Use `E2B_TEMPLATE` to specify a template with that version preinstalled to shorten startup. You do not need to install OpenSpiel on your machine for this entry point.

### Switch to your own tool task

Refer to `BlackjackEnv` or `E2BBlackjackEnv` to define the environment's tools, initial session observation, and reward, then pass the environment to `MultiTurnRollout`. The synchronous call `rollout(trajectories)` returns the complete trajectories at once. To switch to streaming scheduling, pass the same rollout to `StreamingDriver` and iterate over `(rows, facts)`. Both entry points share `ClientCheckpointManager` to publish the new policy, and use `RolloutResources` to close the driver, rollout, and environment in order; release the training handle before you close the client.

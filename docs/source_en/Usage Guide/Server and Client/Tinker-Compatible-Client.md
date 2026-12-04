# Tinker Client

The Tinker Client fits the case where you already have Tinker training code. After `init_tinker_client` is initialized, it patches the Tinker SDK so that it points at the Twinkle Server. Before you reuse a training loop, confirm the loss compatibility scope below.

## Loss compatibility scope

The compatibility layer accepts `cross_entropy` and `importance_sampling`. It does not implement `ppo`, `cispo`, or `dro` yet. For those, it returns HTTP 400 when the task is enqueued, before any gradient is modified; it does not fall back to cross-entropy automatically.

For compatibility with the existing Twinkle cookbook, `importance_sampling` keeps Twinkle's **GRPO loss**: PPO-style clipping (default `epsilon=0.2`), an optional KL penalty (default `beta=0`), and an average over the sequence. This differs from Tinker's [unclipped, token-summed IS objective](https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/), so it is not a fully equivalent replacement for Tinker IS.

Twinkle's DPO extension also uses `importance_sampling`. It requires `ref_logps` on **every** datum and a chosen/rejected alternating layout. Every data-parallel shard must receive complete pairs, including on a single card. Plain RL samples do not need pairing: with a data-parallel size of 1, a batch of 1 or 3 is both valid, but still subject to the usual token and rate limits.

## Initialization

Run `python -m pip install -e . -e ./twinkle_cs/client` in the repository root to install the Tinker SDK version pinned by Twinkle.

```python
# Initialize the Tinker client before importing ServiceClient
from twinkle_client import init_tinker_client

init_tinker_client()

# Use ServiceClient from tinker directly
from tinker import ServiceClient

service_client = ServiceClient(
    base_url='http://localhost:8000',                    # Server address
    api_key=os.environ.get('MODELSCOPE_TOKEN')           # Setting this to your ModelScope token is recommended
)

# Verify the connection: list the models available on the server
for item in service_client.get_server_capabilities().supported_models:
    print("- " + item.model_name)
```

### What init_tinker_client does

Calling `init_tinker_client` automatically does the following:

1. Lets Tinker accept Twinkle API tokens and `twinkle://` checkpoint paths.
2. Adds the authentication information and request headers that the Twinkle Server needs.

After initialization, `from tinker import ServiceClient` connects to the Twinkle Server. Training code can reuse the supported interfaces, but it must follow the loss compatibility scope above.

## Complete training example

> **Note**: in Tinker compatibility mode, `DataLoader` and `Dataset` only support imports from the local `twinkle`, not `twinkle_client`.

```python
import os
import numpy as np
from tqdm import tqdm
from tinker import types
from twinkle_client import init_tinker_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle_client.utils.tinker_datum import input_feature_to_datum

# Step 1: Initialize the Tinker client before importing ServiceClient
init_tinker_client()

from tinker import ServiceClient

base_model = 'Qwen/Qwen3.5-4B'
base_url = 'http://localhost:8000'
api_key = 'EMPTY_API_KEY'

# Step 2: Prepare the dataset
dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=256)
dataset.map(SelfCognitionProcessor('twinkle模型', 'twinkle团队'), load_from_cache_file=False)
dataset.encode(batched=True, load_from_cache_file=False)
dataloader = DataLoader(dataset=dataset, batch_size=8)

# Step 3: Initialize the training client
service_client = ServiceClient(base_url=base_url, api_key=api_key)

# Create the LoRA training client (rank=16 sets the LoRA adapter rank)
training_client = service_client.create_lora_training_client(base_model=base_model, rank=16)

# Step 4: Training loop
for epoch in range(3):
    print(f'Epoch {epoch}')
    for step, batch in tqdm(enumerate(dataloader)):
        # Convert Twinkle InputFeature objects to the Tinker Datum format
        input_datum = [input_feature_to_datum(input_feature) for input_feature in batch]

        # Send the data to the server: forward + backward
        fwdbwd_future = training_client.forward_backward(input_datum, 'cross_entropy')

        # Optimizer update: Adam updates the model weights
        optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

        # Wait for both operations to finish
        fwdbwd_result = fwdbwd_future.result()
        optim_result = optim_future.result()

        # Compute the per-token weighted average log-loss for monitoring
        logprobs = np.concatenate([output['logprobs'].tolist() for output in fwdbwd_result.loss_fn_outputs])
        weights = np.concatenate([example.loss_fn_inputs['weights'].tolist() for example in input_datum])
        print(f'Loss per token: {-np.dot(logprobs, weights) / weights.sum():.4f}')
        print(f'Training Metrics: {optim_result}')

    # Save a checkpoint after each epoch
    save_future = training_client.save_state(f'twinkle-lora-{epoch}')
    save_result = save_future.result()
    print(f'Saved checkpoint to {save_result.path}')
```

## Inference sampling

Tinker compatibility mode supports inference sampling (the server must have a Sampler service configured).

### Sample from training

After training, you can create a sampling client directly from the training client:

```python
# Save the current weights and create a sampling client
sampling_client = training_client.save_weights_and_get_sampling_client(name='my-model')

# Prepare the inference input
prompt = types.ModelInput.from_ints(tokenizer.encode("English: coffee break\nPig Latin:"))
params = types.SamplingParams(
    max_tokens=20,       # Maximum number of tokens to generate
    temperature=0.0,     # Greedy sampling (deterministic output)
    stop=["\n"]          # Stop at a newline
)

# Generate several completions
result = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=8).result()

for i, seq in enumerate(result.sequences):
    print(f"{i}: {tokenizer.decode(seq.tokens)}")
```

### Sample from a checkpoint

You can also load a saved checkpoint for inference:

```python
import os
from tinker import types
from twinkle_client import init_tinker_client
from twinkle.data_format import Message, Trajectory
from twinkle.template import Template

# Initialize the Tinker client before importing ServiceClient
init_tinker_client()

from tinker import ServiceClient

base_model = 'Qwen/Qwen3.5-4B'
base_url = 'http://localhost:8000'
api_key = 'EMPTY_API_KEY'

service_client = ServiceClient(base_url=base_url, api_key=api_key)

# Create a sampling client from a saved checkpoint
sampling_client = service_client.create_sampling_client(
    model_path='twinkle://run_id/weights/checkpoint_name',  # twinkle:// path of the checkpoint
    base_model=base_model
)

# Build the multi-turn conversation input with the Twinkle Template
template = Template(model_id=f'ms://{base_model}')

trajectory = Trajectory(
    messages=[
        Message(role='system', content='You are a helpful assistant'),
        Message(role='user', content='你是谁？'),
    ]
)

input_feature = template.batch_encode([trajectory], add_generation_prompt=True)[0]
input_ids = input_feature['input_ids'].tolist()

prompt = types.ModelInput.from_ints(input_ids)
params = types.SamplingParams(
    max_tokens=50,       # Maximum number of tokens to generate
    temperature=0.2,     # Low temperature for more focused answers
)

# Generate several completions
print('Sampling...')
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=8)
result = future.result()

# Decode and print each response
print('Responses:')
for i, seq in enumerate(result.sequences):
    print(f'{i}: {repr(template.decode(seq.tokens))}')
```

### Publish a checkpoint to ModelScope Hub

After training, you can publish the checkpoint to ModelScope Hub through the REST client:

```python
rest_client = service_client.create_rest_client()

# Publish the checkpoint from the tinker path
# Requires a valid ModelScope token as api_key when the client is initialized
rest_client.publish_checkpoint_from_tinker_path(save_result.path).result()
print("Published checkpoint to ModelScope Hub")
```

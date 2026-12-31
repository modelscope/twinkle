# Twinkle Training Service on ModelScope

Along with open-sourcing the Twinkle framework, we also provide a hosted model training service (Training as a Service) built on ModelScope's backend services. Through this service,
developers can try the Twinkle training API for free.

The model currently running in the cluster is [Qwen/Qwen3.8-27B](https://www.modelscope.cn/models/Qwen/Qwen3.8-27B). Here is how to use it:

## Step 1. Register a ModelScope account and get an API Key

First, register as a ModelScope user. You can also use Twinkle✨ by deploying the service locally.

Registration: https://www.modelscope.cn/

After you register, get the API Key (the access token of the ModelScope platform) on this page: https://www.modelscope.cn/my/access/token .

Endpoint: `base_url="https://www.modelscope.cn/twinkle"`

## Step 2. Go through the cookbook and build on it

We strongly recommend that you go through our [cookbook](https://github.com/modelscope/twinkle/tree/main/cookbook/client/tinker) and build on the training code in it.

Sample code:

```python
import os
from tqdm import tqdm
from tinker import types
from twinkle_client import init_tinker_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle_client.utils.tinker_datum import input_feature_to_datum

base_model = 'ms://Qwen/Qwen3.8-27B'
base_url='https://www.modelscope.cn/twinkle'
api_key=os.environ.get('MODELSCOPE_TOKEN')

# Use twinkle dataset to load the data
dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
dataset.set_template('Qwen3_5Template', model_id=base_model, max_length=256)
dataset.map(SelfCognitionProcessor('Twinkle Model', 'ModelScope Team'), load_from_cache_file=False)
dataset.encode(batched=True, load_from_cache_file=False)
dataloader = DataLoader(dataset=dataset, batch_size=8)

# Initialize Tinker client before importing ServiceClient
init_tinker_client()
from tinker import ServiceClient

service_client = ServiceClient(base_url=base_url, api_key=api_key)
training_client = service_client.create_lora_training_client(base_model=base_model[len('ms://'):], rank=16)

# Training loop: use input_feature_to_datum to transfer the input format
for epoch in range(2):
    for step, batch in tqdm(enumerate(dataloader)):
        input_datum = [input_feature_to_datum(input_feature) for input_feature in batch]

        fwdbwd_future = training_client.forward_backward(input_datum, "cross_entropy")
        optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

        fwdbwd_result = fwdbwd_future.result()
        optim_result = optim_future.result()
        print(f'Training Metrics: {optim_result}')

    result = training_client.save_state(f"twinkle-lora-{epoch}").result()
    print(f'Saved checkpoint for epoch {epoch} to {result.path}')
```

With the Transformers backend, finish the current gradient accumulation, optimizer update, and gradient cleanup (`zero_grad`) before you call Tinker's `save_state()` or Twinkle's `save(..., save_optimizer=True)` to save the training checkpoint. Exporting the model weights only is not subject to this restriction.

With the code above, you can train a self-cognition LoRA whose base model is `Qwen/Qwen3.8-27B`. This LoRA changes the model's name and maker to the names given during training. To run inference with this LoRA:

```python
import os
from tinker import types

from twinkle.data_format import Message, Trajectory
from twinkle.template import Template
from twinkle_client import init_tinker_client

# Step 1: Initialize Tinker client
init_tinker_client()

from tinker import ServiceClient

base_model = 'Qwen/Qwen3.8-27B'
base_url = 'https://www.modelscope.cn/twinkle'

# Step 2: Define the base model and connect to the server
service_client = ServiceClient(
    base_url=base_url,
    api_key=os.environ.get('MODELSCOPE_TOKEN')
)

# Step 3: Create a sampling client by loading weights from a saved checkpoint.
# The model_path is a twinkle:// URI pointing to a previously saved LoRA checkpoint.
# The server will load the base model and apply the LoRA adapter weights.
sampling_client = service_client.create_sampling_client(
    model_path='twinkle://xxx-Qwen_Qwen3.8-27B-xxx/weights/twinkle-lora-1',
    base_model=base_model
)

# Step 4: Load the tokenizer locally to encode the prompt and decode the results
print(f'Using model {base_model}')

template = Template(model_id=f'ms://{base_model}')

trajectory = Trajectory(
    messages=[
        Message(role='system', content='You are a helpful assistant'),
        Message(role='user', content='Who are you?'),
    ]
)

input_feature = template.batch_encode([trajectory], add_generation_prompt=True)[0]

input_ids = input_feature['input_ids'].tolist()

# Step 5: Prepare the prompt and sampling parameters
prompt = types.ModelInput.from_ints(input_ids)
params = types.SamplingParams(
    max_tokens=128,       # Maximum number of tokens to generate
    temperature=0.7,
    stop=['\n']          # Stop generation when a newline character is produced
)

# Step 6: Send the sampling request to the server.
# num_samples=1 generates 1 independent completions for the same prompt.
print('Sampling...')
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
result = future.result()

# Step 7: Decode and print the generated responses
print('Responses:')
for i, seq in enumerate(result.sequences):
    print(f'{i}: {repr(template.decode(seq.tokens))}')
```

Developers can also merge this LoRA with the base model, deploy it with their own service, and call it through the OpenAI standard interface.

> The current service is compatible with the Tinker Client, so use the Tinker cookbook for training. We will later support both the Twinkle and Tinker clients on a single server at the same time.

Developers can customize the dataset, advantage function, reward, template, and so on. The loss part is not customizable at the moment because it runs on the server (for security reasons).
If you need support for an additional loss, upload the loss implementation to [ModelHub](https://modelscope.cn) and contact us in the Q&A group or through an [issue](https://github.com/modelscope/twinkle/issues); once the component is allowlisted you can use it.

## Appendix: supported training methods

This model is a text-only model, so multimodal tasks are not supported yet. For text tasks, you can train with:

1. Regular PT/SFT training methods, including Agentic training
2. Self-sampling RL algorithms such as GRPO/RLOO
3. Distillation methods such as GKD/On-policy; since the ModelScope official endpoint only supports a single model, the other Teacher/Student model must be prepared by the developer

The official environment currently supports LoRA training only, with the following LoRA requirements:

1. Maximum rank=32
2. `modules_to_save` cannot be passed in a training request: whether the head trains is decided by the
   task (e.g. `task_type=seq_cls`). It is written on save: the head name is registered in
   `adapter_config.json` and the head weights are stored as `modules_to_save` keys inside
   `adapter_model.safetensors` (unified PEFT format, identical to a local native-head adapter). When
   loading an adapter that carries the field, only classification/scoring head names are accepted
   (`score`/`classifier`/`output_layer`, or a decision family's `task_head`/`scoring_head`); any other
   name is refused.

# Tinker-Compatible Client - Sampling / Inference Example
#
# Sample from the base model. Set TWINKLE_ADAPTER_URI to a sampler checkpoint
# returned by save_weights_for_sampler under the same server and token to use LoRA.
# Start the server with `twinkle-server launch -c cookbook/client/server/transformer/server_config.yaml`.

import os
from tinker import types

from twinkle.data_format import Message, Trajectory
from twinkle.template import Qwen3_5Template
from twinkle_client import init_tinker_client

# Step 1: Initialize Tinker client
init_tinker_client()

from tinker import ServiceClient

# Step 2: Define the base model and connect to the server
base_model = os.environ.get('TWINKLE_MODEL_ID', 'Qwen/Qwen3.5-4B')
service_client = ServiceClient(
    base_url=os.environ.get('TWINKLE_SERVER_URL', 'http://localhost:8000'),
    api_key=os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY_TOKEN'),
)

# Step 3: Select the base model or its published LoRA weights.
sampling_client = service_client.create_sampling_client(
    model_path=os.environ.get('TWINKLE_ADAPTER_URI') or None,
    base_model=base_model,
)

# Step 4: Load the tokenizer locally to encode the prompt and decode the results
print(f'Using model {base_model}')

template = Qwen3_5Template(model_id=os.environ.get('TWINKLE_TEMPLATE_MODEL_ID', f'ms://{base_model}'))

trajectory = Trajectory(
    messages=[
        Message(role='system', content='You are a helpful assistant'),
        Message(role='user', content='Who are you?'),
    ]
)

input_feature = template.encode(trajectory, add_generation_prompt=True)

input_ids = input_feature['input_ids'].tolist()

# Step 5: Prepare the prompt and sampling parameters
prompt = types.ModelInput.from_ints(input_ids)
params = types.SamplingParams(
    max_tokens=128,       # Maximum number of tokens to generate
    temperature=0.7,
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

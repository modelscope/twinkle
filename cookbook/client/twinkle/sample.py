# Sample from a running Twinkle Server using TWINKLE_SERVER_URL and TWINKLE_SERVER_TOKEN.
# Set TWINKLE_ADAPTER_URI to the URI returned by model.save(..., is_sampler=True)
# under the same server and token to sample with LoRA.
import os

import dotenv

from twinkle_client import init_twinkle_client

dotenv.load_dotenv('.env')


def sample():
    model_id = os.environ.get('TWINKLE_MODEL_ID', 'Qwen/Qwen3.5-4B')
    adapter_uri = os.environ.get('TWINKLE_ADAPTER_URI') or None
    prompts = [
        {'messages': [{'role': 'user', 'content': 'Who are you?'}]},
        {'messages': [{'role': 'user', 'content': 'What can you help me with?'}]},
    ]
    with init_twinkle_client() as client:
        sampler = client.sampler(model_id)
        sampler.set_template('Qwen3_5Template')
        responses = sampler.sample(
            inputs=prompts,
            sampling_params={'max_tokens': 128, 'temperature': 0.7},
            num_samples=2,
            adapter_uri=adapter_uri,
        )
        for prompt, response in zip(prompts, responses, strict=True):
            print(prompt['messages'][0]['content'])
            for index, sequence in enumerate(response.sequences, start=1):
                print(f'  {index}. {sequence.decoded}')


if __name__ == '__main__':
    sample()

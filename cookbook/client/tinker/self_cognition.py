# Tinker-Compatible Client - Self-Cognition Training & Evaluation Example
#
# This script demonstrates two workflows using the Tinker-compatible client:
#   1. train(): Fine-tune a model on a self-cognition dataset so it learns
#      a custom identity (name, author).
#   2. Run with --eval to sample from this run's trained weights.
# Start the server with `twinkle-server launch -c cookbook/client/server/transformer/server_config.yaml`.
import argparse
import os
import numpy as np
from tqdm import tqdm
from tinker import types
from twinkle_client import init_tinker_client
from twinkle.data_format import Message, Trajectory
from twinkle.template import Qwen3_5Template
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.preprocessor import SelfCognitionProcessor
from twinkle_client.utils.tinker_datum import input_feature_to_datum

# Initialize the Tinker client before importing ServiceClient
init_tinker_client()

from tinker import ServiceClient

# The base model to fine-tune / evaluate
base_model = os.environ.get('TWINKLE_MODEL_ID', 'Qwen/Qwen3.5-4B')
base_url = os.environ.get('TWINKLE_SERVER_URL', 'http://localhost:8000')
api_key = os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY_TOKEN')


def train(evaluate_after_training=False):
    # Step 1: Prepare the dataset

    # Load the self-cognition dataset from ModelScope (first 500 examples)
    dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))

    # Apply the chat template matching the base model (max 256 tokens per sample)
    dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=256)

    # Replace placeholder names with custom model/author identity
    dataset.map(SelfCognitionProcessor('twinkle模型', 'twinkle团队'), load_from_cache_file=False)

    # Tokenize and encode the dataset into model-ready input features
    dataset.encode(batched=True, load_from_cache_file=False)

    # Wrap the dataset into a DataLoader that yields batches of size 8
    dataloader = DataLoader(dataset=dataset, batch_size=8)

    # Step 2: Initialize the training client


    service_client = ServiceClient(
        base_url=base_url,
        api_key=api_key
    )

    # Create a LoRA training client for the base model (rank=16 for the LoRA adapter)
    training_client = service_client.create_lora_training_client(base_model=base_model, rank=16)

    # Step 3: Run the training loop

    for epoch in range(3):
        print(f'Epoch {epoch}')
        for step, batch in tqdm(enumerate(dataloader)):
            # Convert each InputFeature into a Datum for the Tinker API
            input_datum = [input_feature_to_datum(input_feature) for input_feature in batch]

            # Send data to server: forward + backward pass (computes gradients)
            fwdbwd_future = training_client.forward_backward(input_datum, 'cross_entropy')

            # Optimizer step: update model weights with Adam
            optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

            # Wait for both operations to complete
            fwdbwd_result = fwdbwd_future.result()
            optim_result = optim_future.result()

            # Compute weighted average log-loss per token for monitoring
            logprobs = np.concatenate([output['logprobs'].tolist() for output in fwdbwd_result.loss_fn_outputs])
            weights = np.concatenate([example.loss_fn_inputs['weights'].tolist() for example in input_datum])
            print(f'Loss per token: {-np.dot(logprobs, weights) / weights.sum():.4f}')
            print(f'Training Metrics: {optim_result}')

        # Save a checkpoint after each epoch
        save_future = training_client.save_state(f'twinkle-lora-{epoch}')
        save_result = save_future.result()
        print(f'Saved checkpoint to {save_result.path}')

    if evaluate_after_training:
        sampler_weights = training_client.save_weights_for_sampler('self-cognition-final').result()
        print(f'Saved sampler weights to {sampler_weights.path}')
        evaluate(service_client, sampler_weights.path)


def evaluate(service_client, weight_path):
    sampling_client = service_client.create_sampling_client(model_path=weight_path, base_model=base_model)

    # Step 2: Prepare the chat prompt

    # Build a multi-turn conversation to test the model's self-cognition
    template = Qwen3_5Template(model_id=f'ms://{base_model}')

    trajectory = Trajectory(
        messages=[
            Message(role='system', content='You are a helpful assistant'),
            Message(role='user', content='你是谁？'),
        ]
    )

    input_feature = template.batch_encode([trajectory], add_generation_prompt=True)[0]

    input_ids = input_feature['input_ids'].tolist()

    # Step 3: Generate responses

    prompt = types.ModelInput.from_ints(input_ids)
    params = types.SamplingParams(
        max_tokens=50,  # Maximum tokens to generate
        temperature=0.2,  # Low temperature for more focused responses
    )

    # Sample 8 independent completions
    print('Sampling...')
    future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=8)
    result = future.result()

    # Decode and print each response
    print('Responses:')
    for i, seq in enumerate(result.sequences):
        print(f'{i}: {repr(template.decode(seq.tokens))}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', action='store_true', help='Sample from this run’s LoRA after training.')
    train(evaluate_after_training=parser.parse_args().eval)

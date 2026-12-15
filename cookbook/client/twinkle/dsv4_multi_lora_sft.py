# Copyright (c) ModelScope Contributors. All rights reserved.
"""Two client training handles sharing one remote DSV4 Transformers deployment."""
import os
from contextlib import ExitStack

from twinkle.dataset import Dataset, DatasetMeta
from twinkle.dataloader import DataLoader
from twinkle_client import init_twinkle_client


def main():
    dataset_id = os.path.expanduser(os.environ['DATASET_ID'])
    if (os.path.isabs(dataset_id) or dataset_id.startswith(('./', '../'))) and not os.path.exists(dataset_id):
        raise FileNotFoundError(f'DATASET_ID points to a local path the client cannot access: {dataset_id!r}')
    dataset = Dataset(dataset_meta=DatasetMeta(dataset_id))
    dataset.set_template('DeepseekV4Template', model_id=os.environ['TOKENIZER_PATH'], max_length=2048)
    dataset.map('SelfCognitionProcessor', init_args={'model_name': 'twinkle', 'model_author': 'ModelScope'})
    dataset.encode(batched=True)
    batch_size = int(os.getenv('DSV4_NPUS', '32'))  # One sample per FSDP rank in the two-node server config.
    if len(dataset) < batch_size:
        raise ValueError(f'Need at least {batch_size} encoded samples for one training step, got {len(dataset)}')
    batches = DataLoader(dataset=dataset, batch_size=batch_size, drop_last=True)
    client = init_twinkle_client(base_url=os.getenv('TWINKLE_SERVER_URL', 'http://localhost:8000'),
                                 api_key=os.getenv('TWINKLE_SERVER_TOKEN', 'EMPTY_TOKEN'))
    with client, ExitStack() as handles:
        tenants = {}
        for name in ('tenant_a', 'tenant_b'):
            model = client.model('dsv4')
            handles.callback(model.close)
            print(f'Registering tenant={name}', flush=True)
            training_id = model.add_adapter_to_model(
                name, dict(r=8, lora_alpha=32, target_modules=['q_a_proj'],
                           target_parameters=['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']))
            print(f'tenant={name} training_id={training_id}', flush=True)
            model.set_template('DeepseekV4Template')
            model.set_processor('InputProcessor', padding_side='right')
            model.set_loss('CrossEntropyLoss')
            model.set_optimizer('AdamW', lr=1e-4)
            tenants[name] = model

        for step, batch in enumerate(batches, start=1):
            for name, model in tenants.items():
                model.forward_backward(inputs=batch)
                model.clip_grad_and_step()
                metrics = model.calculate_metric(is_training=True).result
                print(f'step={step} tenant={name} metrics={metrics}', flush=True)

        for name, model in tenants.items():
            print(name, model.save(name=f'{name}-final', save_optimizer=False).twinkle_path)


if __name__ == '__main__':
    main()

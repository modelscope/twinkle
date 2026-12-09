# Train embedding, reranker, and seq_cls adapters on the same Qwen3.5-4B
# Megatron trainer using server_config_h20_3x8.yaml.
# Set TWINKLE_SERVER_URL and TWINKLE_SERVER_TOKEN, then run from the repo root.
#   python cookbook/client/twinkle/seq_cls.py

from contextlib import closing

import dotenv
from twinkle_client import init_twinkle_client

from twinkle.template import Qwen3_5Template

dotenv.load_dotenv('.env')

# ========== Configuration ==========
MODEL = 'Qwen/Qwen3.5-4B'
NUM_LABELS = 3
LEARNING_RATE = 1e-4

LABELS = ['animal', 'fruit', 'vehicle']
SAMPLES = [
    ('The cat is sleeping on the sofa.', 'animal'),
    ('A dog barked at the mailman.', 'animal'),
    ('The horse galloped across the field.', 'animal'),
    ('An eagle flew over the mountains.', 'animal'),
    ('I ate a crisp red apple.', 'fruit'),
    ('Bananas are rich in potassium.', 'fruit'),
    ('She squeezed fresh oranges for juice.', 'fruit'),
    ('The grapes on the vine are ripe.', 'fruit'),
    ('He drove his car to work.', 'vehicle'),
    ('The train arrived at the station on time.', 'vehicle'),
    ('A bus stopped at the corner.', 'vehicle'),
    ('The airplane took off from the runway.', 'vehicle'),
]


def build_batch(tokenizer):
    """One feature per text; ``labels`` holds the class index of that text."""
    batch = []
    for text, label in SAMPLES:
        input_ids = tokenizer.encode(text)
        batch.append({
            'input_ids': input_ids,
            'attention_mask': [1] * len(input_ids),
            'labels': [LABELS.index(label)],
        })
    return batch


def train():
    if __package__:
        from .embedding import build_minibatch
        from .reranker import build_batch as build_reranker_batch
    else:
        from embedding import build_minibatch
        from reranker import build_batch as build_reranker_batch

    tokenizer = Qwen3_5Template(model_id=f'ms://{MODEL}').tokenizer
    batches = {
        'embedding': build_minibatch(tokenizer),
        'reranker': build_reranker_batch(tokenizer),
        'seq_cls': build_batch(tokenizer),
    }
    losses = {
        'embedding': ('InfonceLoss', {'temperature': 0.1, 'use_batch': True}),
        'reranker': ('PointwiseRerankerLoss', {}),
        'seq_cls': ('SeqClsLoss', {'problem_type': 'single_label_classification', 'num_labels': NUM_LABELS}),
    }
    lora = {'target_modules': ['linear_qkv'], 'r': 4, 'lora_alpha': 8}

    with init_twinkle_client() as client, closing(client.model(MODEL)) as model:
        for task, (loss, kwargs) in losses.items():
            head = {'num_labels': NUM_LABELS} if task == 'seq_cls' else {}
            model.add_adapter_to_model(task, lora, task=task, **head)
            model.set_template('Template', adapter_name=task)
            model.set_processor('InputProcessor', padding_side='right', adapter_name=task)
            model.set_loss(loss, adapter_name=task, **kwargs)
            model.set_optimizer('Adam', lr=LEARNING_RATE, adapter_name=task)

        for task, batch in batches.items():
            for row in batch:
                row.setdefault('position_ids', list(range(len(row['input_ids']))))
            # The 4B trainer has DP=2. Six embedding rows per rank keep whole pairs together.
            model.forward_backward(inputs=batch, task=task, adapter_name=task, micro_batch_size=len(batch) // 2)
            model.clip_grad_and_step(adapter_name=task)


if __name__ == '__main__':
    train()

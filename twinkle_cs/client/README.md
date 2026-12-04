# twinkle-client

Python SDK for calling Twinkle HTTP services.

Install from this checkout (run at the repository root):

```sh
python -m pip install -e . -e ./twinkle_cs/client
```

This distribution depends on `twinkle-kit`, including its training dependencies.
It does not depend on `twinkle-server`.
The shared HTTP contract is provided by `twinkle.protocol` in `twinkle-kit`.

Python import: `twinkle_client`. Command: `twinkle-auto`.

## Train three adapters on one base model

Use a LoRA trainer with three available slots. This example uses the Qwen3.5-4B
Megatron trainer and takes tokenized batches and per-rank microbatch sizes keyed
by task. Keep each embedding group in one microbatch. Set
`TWINKLE_SERVER_URL` and `TWINKLE_SERVER_TOKEN` before connecting.

```python
from contextlib import closing

from twinkle_client import init_twinkle_client


def train_adapters(batches, micro_batch_sizes):
    num_labels = 3
    losses = {
        "embedding": ("InfonceLoss", {"temperature": 0.1, "use_batch": True}),
        "reranker": ("PointwiseRerankerLoss", {}),
        "seq_cls": ("SeqClsLoss", {"problem_type": "single_label_classification", "num_labels": num_labels}),
    }
    lora = {"target_modules": ["linear_qkv"], "r": 4, "lora_alpha": 8}

    with init_twinkle_client() as client, closing(client.model("Qwen/Qwen3.5-4B")) as model:
        for task, (loss, kwargs) in losses.items():
            head = {"num_labels": num_labels} if task == "seq_cls" else {}
            model.add_adapter_to_model(task, lora, task=task, **head)
            model.set_template("Template", adapter_name=task)
            model.set_processor("InputProcessor", padding_side="right", adapter_name=task)
            model.set_loss(loss, adapter_name=task, **kwargs)
            model.set_optimizer("Adam", lr=1e-3, adapter_name=task)

        for task in losses:
            model.forward_backward(
                inputs=batches[task], task=task, adapter_name=task, micro_batch_size=micro_batch_sizes[task]
            )
            model.clip_grad_and_step(adapter_name=task)
```

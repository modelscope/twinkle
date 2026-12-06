# Copyright (c) ModelScope Contributors. All rights reserved.
from unittest.mock import Mock

import torch

from twinkle.sampler.vllm_sampler.vllm_worker_extension import (
    TwinkleWorkerExtension,
    _split_lora_and_base_updates,
)


def test_split_lora_and_modules_to_save_updates():
    head = torch.randn(8, 4)
    lora_a = torch.randn(2, 4)
    lora_b = torch.randn(8, 2)

    lora_weights, base_updates = _split_lora_and_base_updates(
        [
            ("lm_head.weight", head),
            ("model.layers.0.q_proj.lora_A.weight", lora_a),
            ("model.layers.0.q_proj.lora_B.weight", lora_b),
        ]
    )

    assert [name for name, _ in base_updates] == ["lm_head.weight"]
    assert [name for name, _ in lora_weights] == [
        "model.layers.0.q_proj.lora_A.weight",
        "model.layers.0.q_proj.lora_B.weight",
    ]


def test_lora_sync_loads_trained_head_as_base_weight(monkeypatch):
    requests = []

    class FakeLoRARequest:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            requests.append(self)

    monkeypatch.setattr(
        "twinkle.patch.vllm_lora_weights.TensorLoRARequest",
        FakeLoRARequest,
    )

    worker = object.__new__(TwinkleWorkerExtension)
    worker.rank = worker.local_rank = 0
    worker._load_base_weights = Mock()
    worker.add_lora = Mock()
    head = torch.randn(8, 4)
    lora_a = torch.randn(2, 4)
    weights = [
        ("lm_head.weight", head),
        ("model.layers.0.q_proj.lora_A.default.weight", lora_a),
    ]

    TwinkleWorkerExtension._load_weights(
        worker,
        weights,
        peft_config={"r": 2, "modules_to_save": ["lm_head"]},
        base_sync_done=True,
    )

    worker._load_base_weights.assert_called_once()
    base_updates = worker._load_base_weights.call_args.args[0]
    assert [name for name, _ in base_updates] == ["lm_head.weight"]

    worker.add_lora.assert_called_once()
    request = requests[0]
    assert request.lora_tensors == {
        "model.layers.0.q_proj.lora_A.weight": lora_a,
    }
    assert "modules_to_save" not in request.peft_config

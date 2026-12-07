# Copyright (c) ModelScope Contributors. All rights reserved.
import copy

import pytest
import torch


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_chunked_ce_through_transformers_training(tmp_path, monkeypatch, reduction):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from twinkle import Platform, initialize
    from twinkle.model.transformers.transformers import TransformersModel
    from twinkle.patch.transformers_fused_ce import _identity_forward

    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(Platform, "get_local_device", lambda *args, **kwargs: "cpu")
    initialize(mode="local")
    config = LlamaConfig(
        vocab_size=31, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, pad_token_id=0,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    vocab = {"[PAD]": 0, "[UNK]": 1} | {f"t{i}": i for i in range(2, config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordPiece(vocab, unk_token="[UNK]")), pad_token="[PAD]", unk_token="[UNK]",
    ).save_pretrained(tmp_path)

    def model(loss, **kwargs):
        result = TransformersModel(model_id=str(tmp_path), mixed_precision="no", gradient_checkpointing=False)
        result.set_processor("InputProcessor", padding_side="right")
        result.set_optimizer("AdamW", lr=1e-3)
        result.set_loss(loss, reduction=reduction, label_smoothing=0.1, **kwargs)
        return result

    dense = model("CrossEntropyLoss")
    chunked = model("ChunkedLinearCrossEntropyLoss", chunk_size=2)
    dense.add_metric("Accuracy", is_training=True)
    chunked.add_metric("Accuracy", is_training=True)
    inputs = [
        {"input_ids": [2, 3, 4, 5], "labels": [-100, 4, 5, -100], "loss_scale": [0, 0.5, 1, 0]},
        {"input_ids": [3, 4, 5], "labels": [4, 5, -100], "loss_scale": [1, 0.25, 0]},
        {"input_ids": [5, 6, 7], "labels": [-100, 7, -100], "loss_scale": [0, 0.75, 0]},
    ]
    projections = []
    handle = chunked.model.lm_head.register_forward_hook(
        lambda module, args, output: projections.append((module.forward.__func__, output.shape[-1]))
    )
    expected = dense.forward_backward(inputs=copy.deepcopy(inputs), task="causal_lm")
    actual = chunked.forward_backward(inputs=copy.deepcopy(inputs), task="causal_lm", micro_batch_size=2)
    assert projections == [(_identity_forward, config.hidden_size)] * 2
    assert "lm_head" not in actual and actual.get("logits") is None and actual.get("logps") is None
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-6)
    assert dense.calculate_metric(is_training=True)["total_tokens"] == 5
    assert "accuracy" not in chunked.calculate_metric(is_training=True)
    for actual_param, expected_param in zip(chunked.model.parameters(), dense.model.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, atol=1e-6, rtol=1e-5)

    dense.clip_grad_and_step()
    chunked.clip_grad_and_step()
    for actual_param, expected_param in zip(chunked.model.parameters(), dense.model.parameters()):
        torch.testing.assert_close(actual_param, expected_param, atol=1e-6, rtol=1e-5)

    fallback = chunked.forward_only(inputs=copy.deepcopy(inputs), task="causal_lm", return_logits=True)
    assert projections[-1][0] is not _identity_forward and projections[-1][1] == config.vocab_size
    assert fallback["logits"].shape[-1] == config.vocab_size
    assert "lm_head" not in fallback
    scored = chunked.forward_only(inputs=copy.deepcopy(inputs), task="causal_lm", output_fields=("logps",))
    assert projections[-1][0] is not _identity_forward
    assert scored["logps"].shape[-1] == 4
    handle.remove()

@pytest.mark.parametrize("keep_logits", [False, True])
def test_temperature_scales_logps_without_copying_unused_logits(keep_logits):
    from types import SimpleNamespace

    from twinkle.model.transformers.transformers import TransformersModel

    raw = torch.randn(2, 3, 7)
    original = raw.clone()
    labels = torch.tensor([[1, 2, -100], [3, -100, 4]])
    outputs = {"logits": raw}
    outputs = TransformersModel._postprocess_forward_outputs(
        None, outputs, labels=labels, task="causal_lm", temperature=2.0, sampling_masks=None,
        return_logits=False, loss_instance=SimpleNamespace(require_logits=keep_logits, require_logps=True))
    expected = (original / 2).log_softmax(-1).gather(-1, labels.clamp(min=0)[..., None]).squeeze(-1)
    torch.testing.assert_close(outputs["logps"], expected)
    if keep_logits:
        assert outputs["logits"] is raw
        torch.testing.assert_close(raw, original)
    else:
        assert outputs["logits"] is None
        torch.testing.assert_close(raw, original / 2)


def test_forward_postprocess_accepts_read_only_media_properties():
    from dataclasses import dataclass
    from types import SimpleNamespace

    from transformers.utils import ModelOutput

    from twinkle.model.transformers.transformers import TransformersModel

    @dataclass
    class MultimodalOutput(ModelOutput):
        logits: torch.Tensor = None

        @property
        def image_hidden_states(self):
            return self.logits

    raw = MultimodalOutput(logits=torch.ones(1, 2, 3))
    outputs = TransformersModel._postprocess_forward_outputs(
        None, raw, labels=None, task='causal_lm', temperature=1.0, sampling_masks=None,
        return_logits=True, loss_instance=SimpleNamespace())

    assert outputs['logits'] is raw.logits
    assert outputs['image_hidden_states'] is None
    assert raw.image_hidden_states is raw.logits


@pytest.mark.parametrize("field,value,blocked", [
    ("final_logit_softcapping", 30.0, True),
    ("logits_scaling", 8.0, True),
    ("logit_scale", 0.0625, True),
    ("final_logit_softcapping", None, False),
    ("logits_scaling", 1.0, False),
])
def test_fused_head_rejects_models_that_transform_logits_after_the_head(field, value, blocked):
    from types import SimpleNamespace

    from twinkle.loss import ChunkedLinearCrossEntropyLoss
    from twinkle.model.transformers.transformers import _fused_lm_head_context

    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(**{field: value})))
    args = (model, ChunkedLinearCrossEntropyLoss(), torch.tensor([1]), False)
    if blocked:
        with pytest.raises(ValueError, match=field):
            _fused_lm_head_context(*args)
    else:
        # Reaches the patch, which needs a real model; only the guard is under test.
        with pytest.raises(Exception) as err:
            _fused_lm_head_context(*args).__enter__()
        assert not isinstance(err.value, ValueError) or field not in str(err.value)

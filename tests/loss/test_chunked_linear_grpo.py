# Copyright (c) ModelScope Contributors. All rights reserved.
import copy

import pytest
import torch
import torch.nn.functional as F

from twinkle.loss import (
    BNPOLoss,
    ChunkedLinearGRPOLoss,
    CISPOLoss,
    DISLoss,
    DRGRPOLoss,
    GRPOLoss,
    GSPOLoss,
    SAPOLoss,
    torch_loss_mapping,
)
from twinkle.loss.chunked_linear_grpo import _ChunkedLinearLogProbs
from twinkle.utils.torch_utils import selective_log_softmax


def _make_batch(dtype=torch.float64, seed=12, bias=True):
    rng = torch.Generator().manual_seed(seed)
    hidden = torch.randn(2, 5, 4, generator=rng, dtype=dtype, requires_grad=True)
    head = torch.nn.Linear(4, 13, bias=bias, dtype=dtype)
    labels = torch.tensor([[1, 2, -100, 4, 3], [4, 0, 1, -100, 2]])
    old_logps = torch.randn(2, 5, generator=rng, dtype=dtype) - 2.0
    ref_logps = torch.randn(2, 5, generator=rng, dtype=dtype) - 2.0
    advantages = torch.tensor([[0.8], [-1.2]], dtype=dtype)
    return hidden, head, labels, old_logps, ref_logps, advantages


def _dense_ref(loss_fn, hidden, head, labels, *, temperature=1.0, softcap=None, completion_mask=None, **kwargs):
    logits = head(hidden).to(torch.float64 if hidden.dtype == torch.float64 else torch.float32)
    if softcap is not None:
        logits = softcap * (logits / softcap).tanh()
    if temperature != 1.0:
        logits = logits / temperature
    valid = labels != loss_fn.ignore_index
    if completion_mask is not None and not loss_fn._advanced:
        valid = valid & completion_mask.bool()
    safe_labels = labels.masked_fill(~valid, 0)
    if loss_fn.require_entropy:
        logps, entropies = selective_log_softmax(logits, safe_labels, return_entropy=True, vocab_parallel=False)
        outputs = {"logps": logps, "entropies": entropies}
    else:
        outputs = {"logps": selective_log_softmax(logits, safe_labels, vocab_parallel=False)}
    inputs = {"labels": labels} if completion_mask is None else {"labels": labels, "completion_mask": completion_mask}
    return loss_fn(inputs, outputs, **kwargs)


VARIANT_CASES = [
    ("grpo", {}, lambda: GRPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, entropy_coef=0.02)),
    ("gspo", {}, lambda: GSPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, entropy_coef=0.02)),
    ("grpo", {"importance_sampling_level": "sequence_token"},
     lambda: GRPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, importance_sampling_level="sequence_token")),
    ("bnpo", {"token_mean_scope": "micro"},
     lambda: BNPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, token_mean_scope="micro")),
    ("bnpo", {"token_mean_scope": "global"},
     lambda: BNPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, token_mean_scope="global")),
    ("dapo", {"token_mean_scope": "micro"},
     lambda: BNPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, token_mean_scope="micro")),
    ("dr_grpo", {"max_completion_length": 16},
     lambda: DRGRPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, max_completion_length=16)),
    ("cispo", {}, lambda: CISPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05)),
    ("sapo", {"sapo_temperature_pos": 1.1, "sapo_temperature_neg": 0.9},
     lambda: SAPOLoss(epsilon=0.2, beta=0.05, tau_pos=1.1, tau_neg=0.9)),
    ("dis", {"epsilon": 0.3, "epsilon_high": 4.0}, lambda: DISLoss(epsilon=0.3, epsilon_high=4.0, beta=0.05)),
    ("fipo", {}, lambda: GRPOLoss(epsilon=0.2, epsilon_high=0.3, beta=0.05, loss_type="fipo")),
]


@pytest.mark.parametrize("loss_type,extra,ref_factory", VARIANT_CASES)
@pytest.mark.parametrize("fused", [True, False])
def test_variants_match_dense_loss_and_gradients(loss_type, extra, ref_factory, fused):
    hidden, head, labels, old_logps, ref_logps, advantages = _make_batch(dtype=torch.float64, bias=True)
    params = (hidden, head.weight, head.bias)
    ref_fn = ref_factory()
    temperature, softcap = 0.7, 2.5
    completion_mask = torch.tensor([[1, 0, 0, 1, 1], [1, 1, 1, 0, 1]])
    expected = _dense_ref(
        ref_fn, hidden, head, labels, temperature=temperature, softcap=softcap,
        completion_mask=completion_mask, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages,
    )
    expected_grads = torch.autograd.grad(expected["loss"] * 0.6, params)

    loss_fn = ChunkedLinearGRPOLoss(**{
        "chunk_size": 3, "epsilon": 0.2, "epsilon_high": 0.3, "beta": 0.05, "temperature": temperature,
        "softcap": softcap, "loss_type": loss_type, "entropy_coef": ref_fn.entropy_coef, **extra,
    })
    inputs = {"labels": labels, "completion_mask": completion_mask}
    outputs = {"logits": hidden, "lm_head": head} if fused else {"logits": head(hidden)}
    actual = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
    torch.testing.assert_close(actual["loss"], expected["loss"])
    assert actual["num_tokens"] == expected["num_tokens"]
    for got, want in zip(torch.autograd.grad(actual["loss"] * 0.6, params), expected_grads):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("on_policy", [True, False])
@pytest.mark.parametrize("skip", [True, False])
def test_on_policy_and_skip_ignored_parity(on_policy, skip):
    hidden, head, labels, old_logps, ref_logps, advantages = _make_batch(dtype=torch.float64, seed=7)
    old = None if on_policy else old_logps
    params = (hidden, head.weight, head.bias)
    expected = _dense_ref(GRPOLoss(epsilon=0.2, beta=0.04), hidden, head, labels,
                          old_logps=old, ref_logps=ref_logps, advantages=advantages)
    expected_grads = torch.autograd.grad(expected["loss"], params)

    loss_fn = ChunkedLinearGRPOLoss(chunk_size=2, epsilon=0.2, beta=0.04, skip_ignored_tokens=skip)
    actual = loss_fn({"labels": labels}, {"logits": hidden, "lm_head": head},
                     old_logps=old, ref_logps=ref_logps, advantages=advantages)
    torch.testing.assert_close(actual["loss"], expected["loss"])
    for got, want in zip(torch.autograd.grad(actual["loss"], params), expected_grads):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("return_entropy", [False, True])
@pytest.mark.parametrize("use_bias", [True, False])
def test_autograd_gradcheck(return_entropy, use_bias):
    rng = torch.Generator().manual_seed(3)
    hidden = torch.randn(5, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(7, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(7, generator=rng, dtype=torch.float64, requires_grad=True) if use_bias else None
    labels = torch.tensor([0, 2, 1, 6, 3], dtype=torch.long)
    valid = torch.tensor([True, False, True, True, True])
    gradcheck_inputs = (hidden, weight, bias, labels, valid, 2, 0.7, 2.0, return_entropy)
    assert torch.autograd.gradcheck(_ChunkedLinearLogProbs.apply, gradcheck_inputs)


@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "cispo", "dr_grpo"])
@pytest.mark.parametrize("skip", [True, False])
def test_all_ignored_produces_zero_grads(loss_type, skip):
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    head = torch.nn.Linear(4, 7)
    kwargs = {"max_completion_length": 4} if loss_type == "dr_grpo" else {}
    loss_fn = ChunkedLinearGRPOLoss(chunk_size=2, loss_type=loss_type, skip_ignored_tokens=skip, **kwargs)
    result = loss_fn(
        {"labels": torch.full((2, 3), -100)}, {"logits": hidden, "lm_head": head}, advantages=torch.ones(2, 1)
    )
    assert result["loss"].item() == 0.0
    for grad in torch.autograd.grad(result["loss"], (hidden, head.weight, head.bias)):
        assert torch.count_nonzero(grad) == 0


def test_no_advantages_skips_projection_and_keeps_graph(monkeypatch):
    hidden, head, labels, _, _, _ = _make_batch(dtype=torch.float32)
    calls = []
    monkeypatch.setattr(F, "linear", lambda *a, **kw: calls.append(1))
    result = ChunkedLinearGRPOLoss(chunk_size=2)(
        {"labels": labels}, {"logits": hidden, "lm_head": head}, advantages=None
    )
    assert calls == [] and result["loss"].item() == 0.0
    for grad in torch.autograd.grad(result["loss"], (hidden, head.weight, head.bias)):
        assert torch.count_nonzero(grad) == 0


def test_mllm_tail_slice_overlong_and_detached_entropy():
    hidden, head, labels, old_logps, _, advantages = _make_batch(dtype=torch.float64, seed=19)
    extended = torch.cat([torch.randn(2, 3, 4, dtype=torch.float64), hidden.detach()], dim=1).requires_grad_(True)
    truncated = [False, True]
    actual = ChunkedLinearGRPOLoss(chunk_size=2, overlong_filter=True, log_entropy=True)(
        {"labels": labels}, {"logits": extended, "lm_head": head},
        old_logps=old_logps, advantages=advantages, truncated=truncated,
    )
    expected = _dense_ref(GRPOLoss(overlong_filter=True, log_entropy=True), hidden, head, labels,
                          old_logps=old_logps, advantages=advantages, truncated=truncated)
    torch.testing.assert_close(actual["loss"], expected["loss"])
    torch.testing.assert_close(actual["channel_loss"]["entropy"], expected["channel_loss"]["entropy"])
    (d_ext,) = torch.autograd.grad(actual["loss"], (extended,))
    (d_ref,) = torch.autograd.grad(expected["loss"], (hidden,))
    assert torch.count_nonzero(d_ext[:, :3]) == 0
    torch.testing.assert_close(d_ext[:, 3:], d_ref)


def test_bf16_frozen_head_and_chunk_bound(monkeypatch):
    rng = torch.Generator().manual_seed(24)
    hidden = torch.randn(9, 4, generator=rng, requires_grad=True)
    head = torch.nn.Linear(4, 13, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    labels = torch.tensor([0, 1, 2, -100, 4, 5, 6, -100, 8])
    old_logps = torch.randn(1, 9, generator=rng) - 2.0
    advantages = torch.tensor([[0.75]])
    expected = GRPOLoss(epsilon=0.2)({"labels": labels}, {"logits": head(hidden.bfloat16()).unsqueeze(0)},
                                     old_logps=old_logps, advantages=advantages)
    (dh,) = torch.autograd.grad(expected["loss"], (hidden,))

    calls, linear = [], F.linear
    monkeypatch.setattr(F, "linear", lambda inp, w, b=None: (calls.append(inp.shape[0]), linear(inp, w, b))[1])
    result = ChunkedLinearGRPOLoss(chunk_size=3, epsilon=0.2)(
        {"labels": labels}, {"logits": hidden, "lm_head": head}, old_logps=old_logps, advantages=advantages
    )
    result["loss"].backward()
    assert calls == [3, 3, 1, 3, 3, 1] and head.weight.grad is None
    torch.testing.assert_close(result["loss"], expected["loss"])
    torch.testing.assert_close(hidden.grad, dh, atol=0.004, rtol=0.02)


def test_registry_flags_validation_and_micro_batch_helpers():
    assert torch_loss_mapping["chunked_linear_grpo"] is ChunkedLinearGRPOLoss
    for obj in (ChunkedLinearGRPOLoss, ChunkedLinearGRPOLoss()):
        assert obj.require_logits is True and obj.require_logps is False and obj.fused_lm_head is True

    rows = [{"labels": [-100, 1, 2]}, {"labels": [3, -100, -100]}]
    bnpo_global = ChunkedLinearGRPOLoss(loss_type="bnpo", token_mean_scope="global")
    assert bnpo_global.reduction == "sum" and bnpo_global.batch_normalizer(rows) == 3
    assert bnpo_global.micro_batch_scale(rows, [0]) == 1.0
    assert ChunkedLinearGRPOLoss(loss_type="cispo").micro_batch_scale(rows, [0]) == pytest.approx(2 / 3)

    for bad_kwargs, match in [
        ({"chunk_size": 0}, "chunk_size"),
        ({"loss_type": "unknown"}, "loss_type"),
        ({"loss_type": "dr_grpo"}, "max_completion_length"),
        ({"temperature": 0.0}, "temperature"),
        ({"enable_sampling_replay": True}, "sampling replay"),
    ]:
        with pytest.raises(ValueError, match=match):
            ChunkedLinearGRPOLoss(**bad_kwargs)


def test_chunked_grpo_through_transformers_training(tmp_path, monkeypatch):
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

    def build(loss, **kwargs):
        model = TransformersModel(model_id=str(tmp_path), mixed_precision="no", gradient_checkpointing=False)
        model.set_processor("InputProcessor", padding_side="right")
        model.set_optimizer("AdamW", lr=1e-3)
        model.set_loss(loss, epsilon=0.2, beta=0.05, **kwargs)
        model.add_metric("GRPOMetric", is_training=True, epsilon=0.2)
        return model

    dense, chunked = build("GRPOLoss"), build("ChunkedLinearGRPOLoss", chunk_size=2)
    inputs = [
        {"input_ids": [2, 3, 4, 5], "labels": [-100, 4, 5, -100]},
        {"input_ids": [3, 4, 5], "labels": [4, 5, -100]},
        {"input_ids": [5, 6, 7], "labels": [-100, 7, -100]},
    ]
    step_kwargs = dict(old_logps=[[-3.1, -3.2], [-3.3, -3.4], [-3.5]],
                       ref_logps=[[-3.0, -3.1], [-3.2, -3.3], [-3.4]], advantages=[0.8, -0.5, 0.3])

    projections = []
    handle = chunked.model.lm_head.register_forward_hook(
        lambda module, args, output: projections.append((module.forward.__func__, output.shape[-1]))
    )
    expected = dense.forward_backward(inputs=copy.deepcopy(inputs), task="causal_lm", micro_batch_size=2, **step_kwargs)
    actual = chunked.forward_backward(inputs=copy.deepcopy(inputs), task="causal_lm", micro_batch_size=2, **step_kwargs)
    assert projections == [(_identity_forward, config.hidden_size)] * 2
    assert "lm_head" not in actual and actual.get("logits") is None and actual.get("logps") is None
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-5)
    assert isinstance(chunked.calculate_metric(is_training=True), dict)
    for actual_param, expected_param in zip(chunked.model.parameters(), dense.model.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, atol=1e-6, rtol=1e-5)

    dense.clip_grad_and_step()
    chunked.clip_grad_and_step()
    for actual_param, expected_param in zip(chunked.model.parameters(), dense.model.parameters()):
        torch.testing.assert_close(actual_param, expected_param, atol=1e-6, rtol=1e-5)

    fallback = chunked.forward_only(inputs=copy.deepcopy(inputs), task="causal_lm", return_logits=True)
    assert projections[-1][0] is not _identity_forward and fallback["logits"].shape[-1] == config.vocab_size
    scored = chunked.forward_only(inputs=copy.deepcopy(inputs), task="causal_lm", output_fields=("logps",))
    assert projections[-1][0] is not _identity_forward and scored["logps"].shape[-1] == 4
    handle.remove()

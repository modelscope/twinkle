# Copyright (c) ModelScope Contributors. All rights reserved.

"""Host-level fused_log_probs regression on REAL single-rank forward_backward (both hosts).

The resolver unit tests (test_megatron_fused_logps_target / test_fused_lm_head_context) and the
fabricated-runtime recipe tests (test_recipe_micro_batch) never execute the fused logp branch on a
real model. One tiny self-contained Qwen2 checkpoint serves both hosts: the genuine Megatron and
Transformers schedulers run with ``fused_log_probs`` on and off, and the per-token logps must agree,
the gradient must be real, and the fused branch must actually fire. The MultiLora case also
reverse-verifies the ``__init__`` fix: removing the ``_fused_log_probs`` attribute the parallel
constructor sets must turn ``forward_backward`` red.
"""
import importlib.util
import tempfile

import pytest
import torch

pytestmark = [
    pytest.mark.slow,
    pytest.mark.accel(1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA accelerator'),
    pytest.mark.skipif(importlib.util.find_spec('megatron.core') is None
                       or importlib.util.find_spec('mcore_bridge') is None,
                       reason='needs megatron-core and mcore-bridge'),
]


def _tiny_model_dir():
    """A tiny Qwen2 checkpoint with saved random weights and a matching tiny tokenizer.

    Small vocab keeps the random-init logits bounded so bf16 forward/backward stays finite; the
    weights are persisted so the bridge loads a real (if untrained) model rather than re-initializing.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    path = tempfile.mkdtemp()
    vocab = 64
    config = Qwen2Config(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False)
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(path)
    tok = Tokenizer(WordLevel({f't{i}': i for i in range(vocab)}, unk_token='t0'))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='t0', pad_token='t0',
                            bos_token='t1', eos_token='t2').save_pretrained(path)
    return path


def _rows():
    g = torch.Generator().manual_seed(1234)
    out = []
    for length in (12, 9, 16, 7):
        ids = torch.randint(3, 60, (length, ), generator=g).tolist()
        out.append({'input_ids': ids, 'labels': [-100] * 3 + ids[3:]})
    return out


def _flat_logps(out):
    lp = out['logps']
    if isinstance(lp, (list, tuple)):
        return torch.cat([t.detach().float().reshape(-1) for t in lp])
    return lp.detach().float().reshape(-1)


@pytest.fixture
def fused_spy(monkeypatch):
    """Count real invocations of the fused output_processor hook and the fused/dense logp kernels."""
    import twinkle.model.fused_log_probs as flp
    import twinkle.model.megatron.megatron as mm
    counts = {'hook': 0, 'fused': 0, 'dense': 0}
    hook, fused, dense = flp.hidden_states_output_processor, mm._fused_megatron_logps, mm.token_logps_from_logits

    def hook_spy(**kw):
        counts['hook'] += 1
        return hook(**kw)

    def fused_spy(*a, **kw):
        counts['fused'] += 1
        return fused(*a, **kw)

    def dense_spy(*a, **kw):
        counts['dense'] += 1
        return dense(*a, **kw)

    monkeypatch.setattr(flp, 'hidden_states_output_processor', hook_spy)
    monkeypatch.setattr(mm, '_fused_megatron_logps', fused_spy)
    monkeypatch.setattr(mm, 'token_logps_from_logits', dense_spy)
    return counts


@pytest.fixture(scope='module')
def tiny_dir():
    return _tiny_model_dir()


@pytest.fixture(scope='module')
def local_mesh():
    import twinkle
    from twinkle import DeviceMesh
    twinkle.initialize(mode='local', global_device_mesh=DeviceMesh.from_sizes())
    yield
    twinkle.shutdown()


def _assert_fused_matches_dense(counts, lp_f, lp_d, loss_f, loss_d, gn_f, gn_d):
    assert counts['hook'] == 2 and counts['fused'] == 2, f'fused branch did not fire: {counts}'
    assert counts['dense'] == 2, f'dense reference did not materialize logits: {counts}'
    assert lp_f.shape == lp_d.shape
    assert torch.isfinite(torch.tensor([loss_f, loss_d])).all(), (loss_f, loss_d)
    assert gn_f > 0 and gn_d > 0, (gn_f, gn_d)
    rel = ((lp_f - lp_d).abs() / lp_d.abs().clamp(min=1e-6)).max().item()
    assert rel <= 1e-3, f'fused vs dense logps max relative diff {rel} exceeds 1e-3'


def test_megatron_host_fused_logps_matches_dense(tiny_dir, local_mesh, fused_spy):
    from twinkle.loss import DPOLoss
    from twinkle.model import MegatronModel
    model = MegatronModel(model_id=tiny_dir, load_weights=True, fused_log_probs=True, mixed_precision='bf16')
    model.set_loss(DPOLoss(reference_free=True))
    model.set_optimizer('default', lr=1e-4)
    data = _rows()
    group = model.optimizer_group[model._get_default_group()]

    # logps comparison runs with identical weights (no optimizer step in between).
    out_f = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert fused_spy['fused'] == 2 and fused_spy['dense'] == 0
    lp_f = _flat_logps(out_f)
    model.zero_grad()
    model._fused_log_probs = False
    out_d = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert fused_spy['hook'] == 2 and fused_spy['dense'] == 2, fused_spy
    lp_d = _flat_logps(out_d)
    model.zero_grad()
    model._fused_log_probs = True

    # Authoritative grad_norm comes from a real optimizer.step() (lr>0); the distributed optimizer
    # only copies grads into its fp32 main-grad shards during the step, so a pre-step norm reads 0.
    param = next(p for c in model.model for p in c.parameters() if p.requires_grad)
    before = param.detach().float().clone()
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_f = group._last_grad_norm
    delta = (param.detach().float() - before).abs().max().item()
    model._fused_log_probs = False
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_d = group._last_grad_norm
    model._fused_log_probs = True

    assert lp_f.shape == lp_d.shape
    assert torch.isfinite(torch.tensor([out_f['loss'], out_d['loss']])).all()
    assert gn_f > 0 and gn_d > 0 and delta > 0, (gn_f, gn_d, delta)
    rel = ((lp_f - lp_d).abs() / lp_d.abs().clamp(min=1e-6)).max().item()
    assert rel <= 1e-3, f'fused vs dense logps max relative diff {rel} exceeds 1e-3'


def test_multi_lora_host_fused_logps_and_fix4_reverse(tiny_dir, local_mesh, fused_spy):
    from peft import LoraConfig

    from twinkle.loss import DPOLoss
    from twinkle.model.megatron.multi_lora_megatron import MultiLoraMegatronModel
    model = MultiLoraMegatronModel(model_id=tiny_dir, load_weights=True, fused_log_probs=True,
                                   mixed_precision='bf16')
    assert model._fused_log_probs is True  # the parallel __init__ must set the flag (fix4)
    tenant = 'tenant'
    model.add_adapter_to_model(tenant, LoraConfig(r=4, lora_alpha=8, target_modules='all-linear'))
    model.set_loss(DPOLoss(reference_free=True), adapter_name=tenant)
    model.set_optimizer('default', lr=1e-4, adapter_name=tenant)
    data = _rows()
    kw = dict(micro_batch_size=2, task='causal_lm', adapter_name=tenant)

    def grad_norm():
        stash = model._tenant_grads.get(tenant) or {}
        return sum(float(g.detach().float().pow(2).sum()) for g in stash.values() if g is not None) ** 0.5

    out_f = model.forward_backward(inputs=data, **kw)
    assert fused_spy['fused'] == 2 and fused_spy['dense'] == 0
    gn_f, lp_f = grad_norm(), _flat_logps(out_f)
    model.zero_grad(adapter_name=tenant)

    model._fused_log_probs = False
    out_d = model.forward_backward(inputs=data, **kw)
    gn_d, lp_d = grad_norm(), _flat_logps(out_d)
    model.zero_grad(adapter_name=tenant)
    model._fused_log_probs = True

    _assert_fused_matches_dense(fused_spy, lp_f, lp_d, out_f['loss'], out_d['loss'], gn_f, gn_d)

    # Reverse verification: dropping the attribute the parallel __init__ sets must go red.
    del model._fused_log_probs
    with pytest.raises(AttributeError):
        model.forward_backward(inputs=data, **kw)
    model._fused_log_probs = True
    model.zero_grad(adapter_name=tenant)
    restored = model.forward_backward(inputs=data, **kw)
    assert torch.isfinite(torch.tensor([restored['loss']])).all()


def test_transformers_host_fused_logps_matches_dense(tiny_dir, local_mesh, monkeypatch):
    # transformers >= 5.2 kernelizes on the first train() flip and fetches the kernel from the hub;
    # this test is about the logp path, not hub kernels, so keep it offline-hermetic.
    monkeypatch.setenv('USE_HUB_KERNELS', 'NO')
    import twinkle.model.fused_log_probs as flp
    counts = {'fused': 0}
    fused = flp.fused_log_probs_from_head

    def spy(*a, **kw):
        counts['fused'] += 1
        return fused(*a, **kw)

    monkeypatch.setattr(flp, 'fused_log_probs_from_head', spy)

    from twinkle.loss import DPOLoss
    from twinkle.model import TransformersModel
    model = TransformersModel(model_id=tiny_dir, fused_log_probs=True, mixed_precision='bf16')
    model.set_loss(DPOLoss(reference_free=True))
    model.set_optimizer('AdamW', lr=1e-4)
    data = _rows()
    group = model.optimizer_group[model._get_default_group()]

    out_f = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert counts['fused'] > 0, 'fused branch did not fire on the fused pass'
    lp_f = _flat_logps(out_f)
    model.zero_grad()
    model._fused_log_probs = False
    fused_before_dense = counts['fused']
    out_d = model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    assert counts['fused'] == fused_before_dense, 'dense pass must not call the fused kernel'
    lp_d = _flat_logps(out_d)
    model.zero_grad()
    model._fused_log_probs = True

    assert lp_f.shape == lp_d.shape
    assert torch.isfinite(torch.tensor([out_f['loss'], out_d['loss']])).all()
    rel = ((lp_f - lp_d).abs() / lp_d.abs().clamp(min=1e-6)).max().item()
    assert rel <= 1e-3, f'fused vs dense logps max relative diff {rel} exceeds 1e-3'

    # A real optimizer step (lr>0) must move the weights under both paths.
    param = next(p for p in model.model.parameters() if p.requires_grad)
    before = param.detach().float().clone()
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_f = group._last_grad_norm
    delta = (param.detach().float() - before).abs().max().item()
    model._fused_log_probs = False
    model.forward_backward(inputs=data, micro_batch_size=2, task='causal_lm')
    model.clip_grad_and_step(max_grad_norm=1.0)
    gn_d = group._last_grad_norm
    model._fused_log_probs = True
    assert gn_f > 0 and gn_d > 0 and delta > 0, (gn_f, gn_d, delta)


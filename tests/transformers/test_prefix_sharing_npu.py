# Copyright (c) ModelScope Contributors. All rights reserved.
"""Ascend capability checks and mixed-layer checks for shared prefixes."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def npu():
    torch_npu = pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend NPU required')
    torch.manual_seed(42)
    return torch_npu


def _check(name, actual, expected):
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    assert expected.norm() > 0
    error = (actual - expected).norm() / expected.norm()
    print(f'{name}: relative_L2={error.item():.6%} max_abs={(actual - expected).abs().max().item():.6g}', flush=True)
    assert error < 0.03, f'bf16 relative L2 error: {error.item():.5g}'


def test_right_down_varlen_shared_kv(npu):
    # One trunk and two unequal suffixes. Repeated K/V indices must sum gradients.
    samples = [torch.randn(23, 2, 64).bfloat16() for _ in range(4)]
    q, k, v = [x.to('npu').requires_grad_() for x in samples[:3]]
    indices = torch.tensor([*range(11), *range(16), *range(11), *range(16, 23)], device='npu')
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).to('npu')
    output = npu.npu_fusion_attention(
        q, k.index_select(0, indices), v.index_select(0, indices), 2, 'TND',
        atten_mask=mask, scale=64**-0.5, keep_prob=1., sparse_mode=3,
        actual_seq_qlen=(11, 16, 23), actual_seq_kvlen=(11, 27, 45))[0]
    grads = torch.autograd.grad(output, (q, k, v), samples[3].to('npu'))

    q, k, v = [x.float().requires_grad_() for x in samples[:3]]
    visible = torch.ones(23, 23, dtype=torch.bool).tril()
    visible[16:, 11:16] = False
    reference = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=visible).transpose(0, 1)
    _check('FA output', output, reference)
    reference_grads = torch.autograd.grad(reference, (q, k, v), samples[3].float())
    for name, grad, expected in zip(('FA dQ', 'FA dK', 'FA dV'), grads, reference_grads):
        _check(name, grad, expected)


def test_fla_varlen_initial_state_gradient(npu):
    pytest.importorskip('fla')
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    lengths = [67, 35]
    samples = [torch.randn(1, sum(lengths), 2, 64).bfloat16() for _ in range(4)]
    decay = -torch.rand(1, sum(lengths), 2) * 0.1
    beta = torch.rand_like(decay).bfloat16()
    state = torch.randn(2, 2, 64, 64).requires_grad_()
    initial = state.detach().to('npu').requires_grad_()
    cu = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device='npu')
    output, _ = chunk_gated_delta_rule(
        *(x.to('npu').requires_grad_() for x in samples[:3]), g=decay.to('npu'), beta=beta.to('npu'),
        initial_state=initial, cu_seqlens=cu, output_final_state=False, use_qk_l2norm_in_kernel=True)
    dh0, = torch.autograd.grad(output, initial, samples[3].to('npu'))

    references = []
    start = 0
    for i, length in enumerate(lengths):
        span = slice(start, start + length)
        result, _ = torch_chunk_gated_delta_rule(
            *(x[:, span].float() for x in samples[:3]), g=decay[:, span], beta=beta[:, span].float(),
            initial_state=state[i:i + 1], output_final_state=False, use_qk_l2norm_in_kernel=True)
        references.append(result)
        start += length
    reference = torch.cat(references, dim=1)
    expected, = torch.autograd.grad(reference, state, samples[3].float())
    for length, actual, target in zip(lengths, output.split(lengths, dim=1), reference.split(lengths, dim=1)):
        _check(f'FLA output length={length}', actual, target)
    for length, actual, target in zip(lengths, dh0, expected):
        _check(f'FLA dh0 length={length}', actual, target)


@pytest.mark.parametrize('checkpoint', [False, True])
def test_shared_qwen35_layers(npu, checkpoint, monkeypatch):
    """Compare two mixed layers with independent rows, supervising only branch outputs."""
    pytest.importorskip('fla')
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from twinkle.model.transformers.prefix_sharing import pack_shared_prefix
    from twinkle.model.transformers.prefix_varlen import install_prefix_attention
    from twinkle.patch.gdn_padding_free import GatedDeltaNetPaddingFreePatch

    config = qwen.Qwen3_5TextConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        layer_types=['linear_attention', 'full_attention'], num_attention_heads=2, num_key_value_heads=1,
        head_dim=64, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, attn_implementation='flash_attention_2', dtype=torch.bfloat16)
    model = qwen.Qwen3_5ForCausalLM(config).to('npu', dtype=torch.bfloat16).train()
    GatedDeltaNetPaddingFreePatch()(model)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    install_prefix_attention()
    # Prompt-only token IDs let the embedding gradient isolate the shared history.
    tokens = torch.tensor([[token] * length + [answer] * (84 - length)
                           for token, length, answer in [(1, 67, 5), (1, 67, 6), (2, 35, 7), (2, 35, 8)]],
                          device='npu')
    packed = pack_shared_prefix({'input_ids': tokens}, config, shared_gdn=True, varlen=True)
    layout = packed.inputs['twinkle_shared_prefix_layout']
    assert layout.trunks == [67, 35]
    weights = torch.randn(4, 8, 128, device='npu')
    params = (model.get_input_embeddings().weight, model.model.layers[0].linear_attn.in_proj_qkv.weight,
              model.model.layers[1].self_attn.k_proj.weight)

    def evaluate(inputs, restore):
        logits = restore(model(**inputs).logits)[:, -8:].float()
        grads = torch.autograd.grad((weights * logits).mean(), params)
        return logits.detach(), grads[0][1:3], *grads[1:]

    ref = evaluate(dict(input_ids=tokens, use_cache=False), lambda x: x)
    from twinkle.kernel.ops.fla.npu import load_npu_fla_ops

    conv, chunk = load_npu_fla_ops()
    observed = []

    def check_conv(**kwargs):
        observed.append((kwargs['activation'], kwargs['x'].shape[1]))
        return conv(**kwargs)

    mixer = model.model.layers[0].linear_attn
    monkeypatch.setattr(mixer, '_twinkle_npu_fla_ops', (check_conv, chunk), raising=False)
    actual = evaluate(packed.inputs, packed.restore_logits)
    expected_tokens = layout.q_ends[-1] + len(layout.q_ends) * (mixer.conv1d.kernel_size[0] - 1)
    assert observed and all(call == ('silu', expected_tokens) for call in observed)
    layout.verify(config)
    for name, result, expected in zip(('logits', 'prompt embedding grad', 'GDN QKV grad', 'FA K grad'), actual, ref):
        _check(name, result, expected)


@torch.no_grad()
def test_long_ragged_prefix_isolation(npu):
    """Use independent logical rows for the oracle, without building a dense 8K x 8K score matrix."""
    from twinkle.model.transformers.prefix_varlen import pack_varlen, prefix_attention

    trunks = [8193, 71]
    tails = [1, 29, 9, 37]
    width = trunks[0] + max(tails)
    ids = torch.zeros(4, width, dtype=torch.long)
    for i, count in enumerate(tails):
        p = trunks[i // 2]
        ids[i, :p] = 1 + i // 2
        ids[i, p:p + count] = 10 + i
    tokens = ids.to('npu')
    packed = pack_varlen({}, tokens, torch.arange(width, device='npu').expand_as(tokens), tokens.ne(0))
    layout = packed.inputs['twinkle_shared_prefix_layout']
    assert layout.trunks == trunks and layout.branches == tails
    assert layout.parents.tolist() == [0, 0, 1, 1]
    assert packed.inputs['attention_mask'] is None
    total = sum(trunks) + sum(tails)
    # Two query heads share one KV head, as in grouped-query attention.
    q, k, v = [torch.randn(1, heads, total, 64).bfloat16() for heads in (2, 1, 1)]
    q_npu, k_npu, v_npu = (x.to('npu') for x in (q, k, v))
    output = prefix_attention(None, q_npu, k_npu, v_npu, layout, 64**-0.5)[0][0].float().cpu()
    assert torch.isfinite(output).all()
    actual, expected = [], []
    for i, count in enumerate(tails):
        group = i // 2
        p, start = trunks[group], sum(trunks[:group])
        suffix = sum(trunks) + sum(tails[:i])
        indices = torch.cat((torch.arange(start, start + p), torch.arange(suffix, suffix + count)))
        torch.testing.assert_close(packed.restore_indices[i, :p + count].cpu(), indices)
        for col in (p - 1, p, p + count - 1):
            seen = indices[:col + 1]
            query = q[0, :, indices[col]].float()
            keys = k[0, 0].index_select(0, seen).float()
            values = v[0, 0].index_select(0, seen).float()
            expected.append(torch.softmax(query @ keys.T / 8., dim=-1) @ values)
            actual.append(output[indices[col]])
    _check('long ragged GQA', torch.stack(actual), torch.stack(expected))

    # A large change to the first suffix must be observable there and nowhere else.
    changed = v_npu.clone()
    changed[:, :, sum(trunks)] = 1024.
    perturbed = prefix_attention(None, q_npu, k_npu, changed, layout, 64**-0.5)[0][0].float().cpu()
    assert not torch.equal(output[sum(trunks)], perturbed[sum(trunks)])
    keep = torch.arange(total) != sum(trunks)
    torch.testing.assert_close(perturbed[keep], output[keep], atol=1e-5, rtol=1e-5)

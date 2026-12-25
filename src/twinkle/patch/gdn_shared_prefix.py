# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn.functional as F


def supports_shared_gdn(model):
    """The Torch GDN fallback is the first FP32 backend supported by this path."""
    mixers = [
        module.linear_attn for module in model.modules()
        if (getattr(module, 'layer_type', None) or getattr(module, 'block_type', None)) == 'linear_attention'
        and hasattr(module, 'linear_attn')
    ]
    return bool(mixers) and all(
        type(mixer).__name__ == 'Qwen3_5GatedDeltaNet'
        and getattr(type(mixer), '_twinkle_padding_free_gdn_patched', False)
        and getattr(getattr(mixer, 'chunk_gated_delta_rule', None), '__name__', '') == 'torch_chunk_gated_delta_rule'
        and getattr(mixer, 'causal_conv1d_fn', None) is None and mixer.in_proj_qkv.weight.dtype == torch.float32
        for mixer in mixers)


def _segment(mixer, hidden, history=None, state=None, save_state=False):
    batch, length, _ = hidden.shape
    qkv = mixer.in_proj_qkv(hidden).transpose(1, 2).contiguous()
    left = mixer.conv1d.kernel_size[0] - 1
    if history is not None:
        qkv = torch.cat((history.expand(batch, -1, -1), qkv), dim=-1)
    tail = qkv[..., qkv.shape[-1] - left:].contiguous() if save_state else None
    start = left if history is not None else 0
    convolved = F.silu(mixer.conv1d(qkv)[..., start:start + length]).transpose(1, 2)
    query, key, value = convolved.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    repeats = mixer.num_v_heads // mixer.num_k_heads
    query = query.reshape(batch, length, mixer.num_k_heads, mixer.head_k_dim).repeat_interleave(repeats, dim=2)
    key = key.reshape(batch, length, mixer.num_k_heads, mixer.head_k_dim).repeat_interleave(repeats, dim=2)
    value = value.reshape(batch, length, mixer.num_v_heads, mixer.head_v_dim).contiguous()
    decay = -mixer.A_log.float().exp() * F.softplus(mixer.in_proj_a(hidden).float() + mixer.dt_bias)
    output, final = mixer.chunk_gated_delta_rule(
        query,
        key,
        value,
        g=decay,
        beta=mixer.in_proj_b(hidden).sigmoid(),
        initial_state=None if state is None else state.expand(batch, *state.shape[1:]).contiguous(),
        output_final_state=save_state,
        use_qk_l2norm_in_kernel=True,
    )
    gate = mixer.in_proj_z(hidden).reshape(-1, mixer.head_v_dim)
    output = mixer.norm(output.reshape(-1, mixer.head_v_dim), gate)
    return mixer.out_proj(output.reshape(batch, length, mixer.value_dim)), tail, final


def shared_gdn_forward(mixer, hidden, layout):
    prefix, branches = layout
    before, history, state = _segment(mixer, hidden[:, :prefix], save_state=True)
    if hidden.shape[1] == prefix:
        return before
    if state is None or (before.requires_grad and not state.requires_grad and hidden.requires_grad):
        raise RuntimeError('Shared GDN requires a differentiable final recurrent state')
    suffixes = hidden[:, prefix:].reshape(branches, -1, hidden.shape[-1])
    after, _, _ = _segment(mixer, suffixes, history, state)
    return torch.cat((before, after.reshape(1, -1, hidden.shape[-1])), dim=1)


def varlen_gdn_forward(mixer, hidden, layout):
    """One varlen recurrence over trunks and one over branches, with differentiable state fan-out."""
    from twinkle.kernel.ops.fla.npu import installed_fla_ops, load_npu_fla_ops

    ops = installed_fla_ops(mixer) or load_npu_fla_ops()
    if ops is None:
        raise RuntimeError('Shared GDN requires Ascend FLA convolution and recurrence')
    causal_conv1d, chunk_gated_delta_rule = ops

    layout.seen.add(('linear_attention', id(mixer)))
    raw = mixer.in_proj_qkv(hidden)
    left = mixer.conv1d.kernel_size[0] - 1
    source, body = layout.conv_indices(left)
    stream = F.pad(raw, (0, 0, 0, 1)).index_select(1, source)
    # Match the regular Ascend path's fused SiLU rounding. Each segment starts
    # with W-1 guard tokens, so discarded outputs cannot leak across branches.
    conv, _ = causal_conv1d(
        x=stream.contiguous(), weight=mixer.conv1d.weight.squeeze(1), bias=mixer.conv1d.bias, activation='silu')
    conv = conv.reshape_as(stream).index_select(1, body)
    q, k, v = conv.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    heads = mixer.num_v_heads

    def expand(x):
        x = x.reshape(1, -1, mixer.num_k_heads, mixer.head_k_dim)
        return x.repeat_interleave(heads // mixer.num_k_heads, dim=2).contiguous()

    q, k = expand(q), expand(k)
    v = v.reshape(1, -1, heads, mixer.head_v_dim).contiguous()
    g = -mixer.A_log.float().exp() * F.softplus(mixer.in_proj_a(hidden).float() + mixer.dt_bias)
    beta = mixer.in_proj_b(hidden).sigmoid()

    def run(span, cu, initial=None):
        return chunk_gated_delta_rule(
            q[:, span],
            k[:, span],
            v[:, span],
            g=g[:, span],
            beta=beta[:, span],
            cu_seqlens=cu,
            initial_state=initial,
            output_final_state=initial is None and bool(layout.branches),
            use_qk_l2norm_in_kernel=True)

    n = sum(layout.trunks)
    output, final = run(slice(0, n), layout.cu_trunks)
    if layout.branches:
        if final is None or (output.requires_grad and not final.requires_grad):
            raise RuntimeError('FLA did not return differentiable shared trunk states')
        initial = final.index_select(0, layout.parents)
        suffix, _ = run(slice(n, None), layout.cu_branches, initial)
        output = torch.cat((output, suffix), dim=1)
    gate = mixer.in_proj_z(hidden).reshape(-1, mixer.head_v_dim)
    output = mixer.norm(output.reshape(-1, mixer.head_v_dim), gate)
    return mixer.out_proj(output.reshape(1, -1, mixer.value_dim))

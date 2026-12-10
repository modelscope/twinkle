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

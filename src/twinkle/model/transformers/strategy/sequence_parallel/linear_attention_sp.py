import warnings
from functools import wraps
from importlib import import_module
from inspect import signature, unwrap
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available

from twinkle.kernel.ops.fla import npu
from twinkle.model.transformers.strategy.sequence_parallel.utils import (
    get_packed_cu_seqlens_from_sequence_parallel_context,
    head_to_seq_shard,
    seq_to_head_shard,
)
from twinkle.patch import Patch

if is_flash_linear_attention_available():
    from fla.modules.convolution import causal_conv1d as _FLA_CAUSAL_CONV1D_FN
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_CHUNK_GATED_DELTA_RULE
else:
    _FLA_CAUSAL_CONV1D_FN = None
    _FLA_CHUNK_GATED_DELTA_RULE = None

if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn as _CAUSAL_CONV1D_FN
else:
    _CAUSAL_CONV1D_FN = None

_SP_LINEAR_KERNEL_FALLBACK_WARNING = (
    'flash-linear-attention is not available; falling back to torch implementations for Qwen3.5 linear attention '
    'sequence parallel. This fallback only supports non-packed sequences.')


def _sp_is_enabled(sequence_parallel_context) -> bool:
    return bool(sequence_parallel_context is not None and getattr(sequence_parallel_context, 'world_size', 1) > 1)


def _get_sp_rank(sequence_parallel_context) -> int:
    if not _sp_is_enabled(sequence_parallel_context):
        return 0
    if getattr(sequence_parallel_context, '_sp_group', None) is None:
        return 0
    return dist.get_rank(group=sequence_parallel_context._sp_group)


def _get_local_padding_mask(
    attention_mask: torch.Tensor,
    local_seq_len: int,
    sequence_parallel_context,
) -> torch.Tensor:
    if attention_mask.shape[-1] == local_seq_len or not _sp_is_enabled(sequence_parallel_context):
        return attention_mask
    return sequence_parallel_context.split(
        attention_mask,
        dim=1,
        position_ids=sequence_parallel_context.real_position_ids,
    )


def _apply_conv_activation(x: torch.Tensor, activation) -> torch.Tensor:
    if activation is None:
        return x
    if activation in ('silu', 'swish'):
        return F.silu(x)
    if callable(activation):
        return activation(x)
    from transformers.activations import ACT2FN
    if activation in ACT2FN:
        return ACT2FN[activation](x)
    raise ValueError(f'Unsupported causal conv activation: {activation!r}')


def _linear_attention_kernels(mod: torch.nn.Module, hidden_states: torch.Tensor):
    """Choose SP kernels without replacing the native HF layer's operators."""
    on_npu = npu.is_npu_tensor(hidden_states)
    npu_ops = getattr(mod, '_twinkle_npu_fla_ops', None)
    if on_npu and npu_ops is not None:
        return *npu_ops, False

    def _torch_causal_conv1d_fn(
        *,
        x,
        weight,
        bias=None,
        activation=None,
        seq_idx=None,
        backend=None,
        cu_seqlens=None,
    ):
        # Fallback priority:
        # 1. flash-linear-attention kernels handle padding_free/packed cu_seqlens and are selected above.
        # 2. causal-conv1d package accelerates non-packed convolution when flash-linear-attention is unavailable.
        # 3. plain torch conv1d is the final non-packed fallback.
        del backend
        if cu_seqlens is not None:
            raise NotImplementedError(
                'Qwen3.5 linear attention sequence parallel with padding_free/packed inputs requires '
                'flash-linear-attention. The torch fallback only supports non-packed sequences. '
                'Please install flash-linear-attention or disable padding_free/packing.')
        if not on_npu and _CAUSAL_CONV1D_FN is not None:
            out = _CAUSAL_CONV1D_FN(
                x=x.transpose(1, 2).contiguous(),
                weight=weight,
                bias=bias,
                activation=activation,
                seq_idx=seq_idx,
            )
            if isinstance(out, tuple):
                out = out[0]
            return out.transpose(1, 2).contiguous()
        seq_len = x.shape[1]
        x = x.transpose(1, 2).contiguous()
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])
        out = _apply_conv_activation(out[:, :, :seq_len], activation)
        return out.transpose(1, 2).contiguous()

    if not on_npu and _FLA_CAUSAL_CONV1D_FN is not None and _FLA_CHUNK_GATED_DELTA_RULE is not None:
        return _FLA_CAUSAL_CONV1D_FN, _FLA_CHUNK_GATED_DELTA_RULE, False

    modeling_module = import_module(mod.__class__.__module__)
    torch_chunk_gated_delta_rule = getattr(modeling_module, 'torch_chunk_gated_delta_rule')
    if on_npu:
        torch_chunk_gated_delta_rule = getattr(torch_chunk_gated_delta_rule, '__wrapped__',
                                              torch_chunk_gated_delta_rule)
    warnings.warn(_SP_LINEAR_KERNEL_FALLBACK_WARNING, stacklevel=2)
    return _torch_causal_conv1d_fn, torch_chunk_gated_delta_rule, True


def _iter_qwen35_gated_delta_net_classes():
    class_specs = (
        ('transformers.models.qwen3_5.modeling_qwen3_5', 'Qwen3_5GatedDeltaNet'),
        ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeGatedDeltaNet'),
        ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextGatedDeltaNet'),
        ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextGatedDeltaNet'),
    )
    for module_name, class_name in class_specs:
        try:
            modeling_module = import_module(module_name)
            yield getattr(modeling_module, class_name)
        except Exception:
            continue


def _get_local_conv_weights(
    mod: torch.nn.Module,
    *,
    sp_rank: int,
    local_num_k_heads: int,
    local_num_v_heads: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    local_key_dim = local_num_k_heads * mod.head_k_dim
    local_value_dim = local_num_v_heads * mod.head_v_dim
    conv_weight = mod.conv1d.weight.squeeze(1)
    if conv_weight.shape[0] != (2 * mod.key_dim + mod.value_dim):
        raise ValueError(
            f'Unexpected conv weight dim {conv_weight.shape[0]}, expected {2 * mod.key_dim + mod.value_dim}.')
    key_offset = sp_rank * local_key_dim
    value_offset = sp_rank * local_value_dim
    local_q_weight = conv_weight[key_offset:key_offset + local_key_dim]
    local_k_weight = conv_weight[mod.key_dim + key_offset:mod.key_dim + key_offset + local_key_dim]
    local_v_weight = conv_weight[2 * mod.key_dim + value_offset:2 * mod.key_dim + value_offset + local_value_dim]
    local_conv_weight = torch.cat([local_q_weight, local_k_weight, local_v_weight], dim=0)

    conv_bias = getattr(mod.conv1d, 'bias', None)
    if conv_bias is None:
        return local_conv_weight, None
    local_q_bias = conv_bias[key_offset:key_offset + local_key_dim]
    local_k_bias = conv_bias[mod.key_dim + key_offset:mod.key_dim + key_offset + local_key_dim]
    local_v_bias = conv_bias[2 * mod.key_dim + value_offset:2 * mod.key_dim + value_offset + local_value_dim]
    return local_conv_weight, torch.cat([local_q_bias, local_k_bias, local_v_bias], dim=0)


class Qwen3_5GatedDeltaNetUlyssesPatch(Patch):

    @staticmethod
    def _run_forward(
        mod: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        cache_params=None,
        cache_position=None,
        attention_mask: Optional[torch.Tensor] = None,
        sequence_parallel_context=None,
    ) -> torch.Tensor:
        causal_conv1d, chunk_gated_delta_rule, using_torch_fallback = _linear_attention_kernels(mod, hidden_states)
        modeling_module = import_module(mod.__class__.__module__)
        apply_mask_to_padding_states = getattr(modeling_module, 'apply_mask_to_padding_states')

        local_attention_mask = attention_mask
        if _sp_is_enabled(sequence_parallel_context):
            # New HF recurrent-mask helpers crop to the tail on every rank.
            # Recover the owning batch's global mask before selecting this rank.
            global_mask = sequence_parallel_context.extra_kwargs.get('attention_mask')
            if torch.is_tensor(global_mask) and global_mask.dim() == 2:
                local_attention_mask = global_mask
        if torch.is_tensor(local_attention_mask) and local_attention_mask.dim() == 2:
            local_attention_mask = _get_local_padding_mask(
                local_attention_mask,
                hidden_states.shape[1],
                sequence_parallel_context,
            )
            # Ulysses alignment padding can put zeroed padding rows in any local shard,
            # including batch==1 shards that apply_mask_to_padding_states skips. Mask the
            # padding rows explicitly so they stay zero in forward AND backward, matching
            # the FA2 varlen unpad semantics for sequence-parallel padding rows.
            hidden_states = hidden_states * local_attention_mask.to(hidden_states.dtype)[:, :, None]
        else:
            hidden_states = apply_mask_to_padding_states(hidden_states, local_attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        has_previous_state = bool(cache_params is not None and getattr(cache_params, 'has_previous_state', False))
        use_precomputed_states = has_previous_state and seq_len == 1 and cache_position is not None
        if use_precomputed_states:
            raise NotImplementedError(
                'Qwen3.5 linear attention sequence parallel only supports training/prefill paths; decode with '
                'cached states is not supported.')

        mixed_qkv = mod.in_proj_qkv(hidden_states)
        z = mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)
        b = mod.in_proj_b(hidden_states)
        a = mod.in_proj_a(hidden_states)

        sp_enabled = _sp_is_enabled(sequence_parallel_context)
        if sp_enabled:
            sp_world_size = int(sequence_parallel_context.sp_world_size)
            if mod.num_k_heads % sp_world_size != 0 or mod.num_v_heads % sp_world_size != 0:
                raise RuntimeError(
                    'Qwen3.5 linear attention sequence parallel requires sp_world_size to divide both '
                    f'linear_num_key_heads ({mod.num_k_heads}) and linear_num_value_heads ({mod.num_v_heads}).')
            local_num_k_heads = mod.num_k_heads // sp_world_size
            local_num_v_heads = mod.num_v_heads // sp_world_size
            q_proj, k_proj, v_proj = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
            q_proj = q_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
            k_proj = k_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
            v_proj = v_proj.reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)
            q_proj = seq_to_head_shard(q_proj, sequence_parallel_context)
            k_proj = seq_to_head_shard(k_proj, sequence_parallel_context)
            v_proj = seq_to_head_shard(v_proj, sequence_parallel_context)
            b = seq_to_head_shard(b.reshape(batch_size, seq_len, mod.num_v_heads, 1),
                                  sequence_parallel_context).squeeze(-1)
            a = seq_to_head_shard(a.reshape(batch_size, seq_len, mod.num_v_heads, 1),
                                  sequence_parallel_context).squeeze(-1)
            seq_after_shard = q_proj.shape[1]
            mixed_qkv = torch.cat(
                (
                    q_proj.reshape(batch_size, seq_after_shard, local_num_k_heads * mod.head_k_dim),
                    k_proj.reshape(batch_size, seq_after_shard, local_num_k_heads * mod.head_k_dim),
                    v_proj.reshape(batch_size, seq_after_shard, local_num_v_heads * mod.head_v_dim),
                ),
                dim=-1,
            )
            sp_rank = _get_sp_rank(sequence_parallel_context)
            conv_weight, conv_bias = _get_local_conv_weights(
                mod, sp_rank=sp_rank, local_num_k_heads=local_num_k_heads, local_num_v_heads=local_num_v_heads)
        else:
            local_num_k_heads = mod.num_k_heads
            local_num_v_heads = mod.num_v_heads
            sp_rank = 0
            b = b.reshape(batch_size, seq_len, mod.num_v_heads)
            a = a.reshape(batch_size, seq_len, mod.num_v_heads)
            conv_weight = mod.conv1d.weight.squeeze(1)
            conv_bias = getattr(mod.conv1d, 'bias', None)

        packed_cu_seqlens = get_packed_cu_seqlens_from_sequence_parallel_context(
            sequence_parallel_context,
            device=mixed_qkv.device,
        )
        extra_kwargs = getattr(sequence_parallel_context, 'extra_kwargs', {})
        if bool(extra_kwargs.get('padding_free', False)) and packed_cu_seqlens is None:
            raise ValueError(
                'Qwen3.5 sequence parallel with padding_free/packed inputs requires packed sequence metadata '
                '(for example valid position_ids).')
        if using_torch_fallback and packed_cu_seqlens is not None:
            raise NotImplementedError(
                'Qwen3.5 linear attention sequence parallel with padding_free/packed inputs requires '
                'flash-linear-attention. The torch fallback only supports non-packed sequences. '
                'Please install flash-linear-attention or disable padding_free/packing.')
        if cache_params is not None:
            cache_params.conv_states[mod.layer_idx] = F.pad(
                mixed_qkv.transpose(1, 2).contiguous(), (mod.conv_kernel_size - mixed_qkv.shape[1], 0))
        mixed_qkv = causal_conv1d(
            x=mixed_qkv,
            weight=conv_weight,
            bias=conv_bias,
            activation=mod.activation,
            seq_idx=None,
            backend='triton',
            cu_seqlens=packed_cu_seqlens,
        )
        if isinstance(mixed_qkv, tuple):
            mixed_qkv = mixed_qkv[0]
        if mixed_qkv.dim() == 2:
            mixed_qkv = mixed_qkv.unsqueeze(0)
        if mixed_qkv.dim() != 3:
            raise ValueError(f'Unexpected conv output dims: {tuple(mixed_qkv.shape)}')

        local_key_dim = local_num_k_heads * mod.head_k_dim
        local_value_dim = local_num_v_heads * mod.head_v_dim
        query, key, value = torch.split(mixed_qkv, [local_key_dim, local_key_dim, local_value_dim], dim=-1)
        query = query.reshape(batch_size, query.shape[1], local_num_k_heads, mod.head_k_dim)
        key = key.reshape(batch_size, key.shape[1], local_num_k_heads, mod.head_k_dim)
        value = value.reshape(batch_size, value.shape[1], local_num_v_heads, mod.head_v_dim)

        beta = b.sigmoid()
        head_slice = slice(sp_rank * local_num_v_heads,
                           (sp_rank + 1) * local_num_v_heads) if sp_enabled else slice(None)
        g = -mod.A_log[head_slice].float().exp() * F.softplus(a.float() + mod.dt_bias[head_slice])

        if local_num_v_heads // local_num_k_heads > 1:
            repeat = local_num_v_heads // local_num_k_heads
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)

        chunk_kwargs = {
            'g': g,
            'beta': beta,
            'initial_state': None,
            'output_final_state': cache_params is not None,
            'use_qk_l2norm_in_kernel': True,
        }
        if packed_cu_seqlens is not None:
            chunk_kwargs['cu_seqlens'] = packed_cu_seqlens
        core_attn_out, last_recurrent_state = chunk_gated_delta_rule(query, key, value, **chunk_kwargs)

        if cache_params is not None:
            cache_params.recurrent_states[mod.layer_idx] = last_recurrent_state

        if sp_enabled:
            core_attn_out = head_to_seq_shard(core_attn_out, sequence_parallel_context)
        core_attn_out = mod.norm(core_attn_out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, local_value_dim if not sp_enabled else mod.value_dim)
        return mod.out_proj(core_attn_out)

    def __call__(self, module, *args, **kwargs):
        del module, args
        sequence_parallel = kwargs.get('sequence_parallel', None)
        if sequence_parallel is None:
            return
        if int(getattr(sequence_parallel, 'rp_world_size', 1) or 1) > 1:
            raise NotImplementedError('Qwen3.5 linear attention sequence parallel does not support rp_world_size > 1 '
                                      '(derived ring attention).')

        for gated_delta_net_cls in _iter_qwen35_gated_delta_net_classes():
            if getattr(gated_delta_net_cls, '_twinkle_sp_linear_patched', False):
                continue

            origin_forward = gated_delta_net_cls.forward
            origin_param_names = tuple(signature(unwrap(origin_forward)).parameters)[2:]

            @wraps(origin_forward)
            def sp_linear_forward(
                mod,
                hidden_states: torch.Tensor,
                *args,
                _origin_forward=origin_forward,
                _origin_param_names=origin_param_names,
                **extra_kwargs,
            ):
                from . import _attention_context
                if 'sequence_parallel_context' in extra_kwargs:
                    sequence_parallel_context = extra_kwargs.pop('sequence_parallel_context')
                else:
                    sequence_parallel_context = _attention_context(mod)
                if not _sp_is_enabled(sequence_parallel_context):
                    return _origin_forward(
                        mod,
                        hidden_states,
                        *args,
                        **extra_kwargs,
                    )
                bound = dict(zip(_origin_param_names, args))
                cache_params = bound.get(
                    'cache',
                    bound.get('cache_params', extra_kwargs.get('cache', extra_kwargs.get('cache_params'))),
                )
                cache_position = bound.get('cache_position', extra_kwargs.get('cache_position'))
                attention_mask = bound.get('attention_mask', extra_kwargs.get('attention_mask'))
                return Qwen3_5GatedDeltaNetUlyssesPatch._run_forward(
                    mod,
                    hidden_states,
                    cache_params=cache_params,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                    sequence_parallel_context=sequence_parallel_context,
                )

            gated_delta_net_cls.forward = sp_linear_forward
            gated_delta_net_cls._twinkle_sp_linear_patched = True

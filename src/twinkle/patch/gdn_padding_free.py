# Copyright (c) ModelScope Contributors. All rights reserved.

import torch
import transformers
from functools import wraps
from inspect import unwrap
from packaging.version import Version
from typing import Optional

from twinkle import Platform
from twinkle.patch import Patch
from twinkle.utils.transformers_utils import is_flash_linear_attention_available, is_gated_delta_net
from twinkle.utils.utils import call_with_supported_kwargs

_TRANSFORMERS_GE_5_23 = Version(transformers.__version__) >= Version('5.23.0')


def _find_gdn_class_pairs(module: Optional[torch.nn.Module], enable_sp: bool):
    if module is None or enable_sp:
        return ()
    class_pairs = []
    for layer in module.modules():
        gdn = getattr(layer, 'linear_attn', None)
        if not isinstance(gdn, torch.nn.Module):
            continue
        # Match concrete classes without inheriting support through the MRO.
        if not is_gated_delta_net(gdn):
            continue
        # Since Transformers 5.23, replacing decoder.forward bypasses its checkpoint wrapper.
        # These decoders already forward varlen kwargs, as does Qwen4Exp on older versions.
        native_decoder = _TRANSFORMERS_GE_5_23 or type(gdn).__name__ == 'Qwen4ExpTextGatedDeltaNet'
        decoder_cls = None if native_decoder else type(layer)
        pair = (decoder_cls, type(gdn))
        if pair not in class_pairs:
            class_pairs.append(pair)
    return tuple(class_pairs)


def _get_flash_linear_attention_kernels():
    if not is_flash_linear_attention_available():
        raise NotImplementedError(
            'padding_free/packed inputs require flash-linear-attention for GatedDeltaNet. '
            'The native torch GatedDeltaNet implementation does not reset linear-attention state at packed '
            'sequence boundaries. Please install flash-linear-attention or disable padding_free/packing.')
    from fla.modules.convolution import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return causal_conv1d, chunk_gated_delta_rule


def _patch_gdn_kernels_for_cu_seqlens(
    mod: torch.nn.Module,
    *,
    cu_seqlens: torch.Tensor,
    origin_forward,
    forward_args,
    forward_kwargs,
) -> torch.Tensor:
    from twinkle.kernel.ops.fla.npu import causal_conv1d_channel_first, installed_fla_ops, is_npu_tensor

    is_npu = is_npu_tensor(forward_args[0])
    npu_ops = installed_fla_ops(mod)
    if is_npu:
        if npu_ops is None:
            raise NotImplementedError('Packed GatedDeltaNet on Ascend requires the NPU flash-linear-attention kernels.')
        causal_conv1d, chunk_gated_delta_rule = npu_ops
    else:
        causal_conv1d, chunk_gated_delta_rule = _get_flash_linear_attention_kernels()

    # Older Transformers stores callables on the instance; newer versions call
    # modeling globals. Prefer instance attributes, including a None conv fallback.
    modeling_globals = unwrap(origin_forward).__globals__
    from dis import get_instructions

    native_globals = any(
        instruction.opname == 'LOAD_GLOBAL' and instruction.argval in {'causal_conv1d_fn', 'causal_conv1d_forward'}
        for instruction in get_instructions(unwrap(origin_forward)))
    conv_namespace = mod.__dict__ if 'causal_conv1d_fn' in mod.__dict__ and not native_globals else modeling_globals
    chunk_namespace = (
        mod.__dict__ if 'chunk_gated_delta_rule' in mod.__dict__ and not native_globals else modeling_globals)
    chunk_name = 'chunk_gated_delta_rule' if chunk_namespace is mod.__dict__ else 'torch_chunk_gated_delta_rule'
    old_conv_fn = conv_namespace['causal_conv1d_fn']
    old_chunk_rule = chunk_namespace[chunk_name]

    if is_npu:

        def causal_conv1d_wrapper(hidden_states=None, weight=None, bias=None, activation=None, **kwargs):
            if hidden_states is None:
                hidden_states = kwargs.pop('x')
            kwargs.pop('seq_idx', None)
            kwargs.pop('backend', None)
            return causal_conv1d_channel_first(
                causal_conv1d,
                hidden_states,
                weight,
                bias,
                activation,
                cu_seqlens=cu_seqlens.to(dtype=torch.int32, device=hidden_states.device),
            )
    else:

        def causal_conv1d_wrapper(hidden_states=None, weight=None, bias=None, activation=None, **kwargs):
            if hidden_states is None:
                hidden_states = kwargs.pop('x')
            kwargs.pop('seq_idx', None)
            kwargs.pop('backend', None)
            output = causal_conv1d(
                x=hidden_states.transpose(1, 2).contiguous(),
                weight=weight,
                bias=bias,
                activation=activation,
                cu_seqlens=cu_seqlens.to(dtype=torch.int32, device=hidden_states.device),
                backend='triton',
            )
            if isinstance(output, tuple):
                output = output[0]
            return output.transpose(1, 2).contiguous()

    def chunk_gated_delta_rule_wrapper(query, key, value, **kwargs):
        kwargs['cu_seqlens'] = cu_seqlens.to(dtype=torch.int32, device=query.device)
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    conv_namespace['causal_conv1d_fn'] = causal_conv1d_wrapper
    chunk_namespace[chunk_name] = chunk_gated_delta_rule_wrapper
    try:
        # Bound kernel wrappers own sequence boundaries; native forwards must not leak FA metadata to FLA.
        forward_kwargs = {
            key: value
            for key, value in forward_kwargs.items()
            if key not in {'cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'}
        }
        return call_with_supported_kwargs(origin_forward, mod, *forward_args, **forward_kwargs)
    finally:
        conv_namespace['causal_conv1d_fn'] = old_conv_fn
        chunk_namespace[chunk_name] = old_chunk_rule


class GatedDeltaNetPaddingFreePatch(Patch):

    @staticmethod
    def is_applicable(module: torch.nn.Module, *, enable_sp: bool = False) -> bool:
        """Detect supported GatedDeltaNet layers by type, rather than model names."""
        return bool(_find_gdn_class_pairs(module, enable_sp))

    def __call__(self, module, *args, **kwargs):
        del args
        gdn_class_pairs = _find_gdn_class_pairs(
            module,
            bool(kwargs.get('enable_sp', False)),
        )
        if not gdn_class_pairs:
            return
        module._twinkle_gdn_padding_free_patched = True
        on_npu = Platform.device_prefix() == 'npu'

        for decoder_layer_cls, gated_delta_net_cls in gdn_class_pairs:
            if not on_npu and getattr(gated_delta_net_cls, '_twinkle_sp_linear_patched', False):
                continue

            if decoder_layer_cls is not None and not getattr(decoder_layer_cls,
                                                             '_twinkle_padding_free_cu_seqlens_patched', False):
                origin_decoder_forward = decoder_layer_cls.forward

                def decoder_forward(
                    layer,
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: Optional[torch.Tensor] = None,
                    position_ids: Optional[torch.Tensor] = None,
                    past_key_values=None,
                    cache_position: Optional[torch.Tensor] = None,
                    _origin_decoder_forward=origin_decoder_forward,
                    **extra_kwargs,
                ):
                    layer_type = getattr(layer, 'layer_type', None) or getattr(layer, 'block_type', None)
                    shared_layout = extra_kwargs.pop('twinkle_shared_prefix_layout', None)
                    if layer_type != 'linear_attention' or (shared_layout is None
                                                            and extra_kwargs.get('cu_seq_lens_q') is None):
                        if shared_layout is not None and not isinstance(shared_layout, tuple):
                            extra_kwargs['twinkle_shared_prefix_layout'] = shared_layout
                        call_kwargs = {
                            'hidden_states': hidden_states,
                            'position_embeddings': position_embeddings,
                            'attention_mask': attention_mask,
                            'position_ids': position_ids,
                            **extra_kwargs,
                        }
                        if past_key_values is not None:
                            call_kwargs['past_key_values'] = past_key_values
                        if cache_position is not None:
                            call_kwargs['cache_position'] = cache_position
                        return call_with_supported_kwargs(_origin_decoder_forward, layer, **call_kwargs)
                    cu_seq_lens_q = extra_kwargs.pop('cu_seq_lens_q', None)
                    extra_kwargs.pop('cu_seq_lens_k', None)
                    extra_kwargs.pop('max_length_q', None)
                    extra_kwargs.pop('max_length_k', None)

                    residual = hidden_states
                    hidden_states = layer.input_layernorm(hidden_states)
                    attn_kwargs = {
                        'hidden_states': hidden_states,
                        'attention_mask': attention_mask,
                        'cu_seq_lens_q': cu_seq_lens_q,
                        **extra_kwargs,
                    }
                    if past_key_values is not None:
                        attn_kwargs['cache_params'] = past_key_values
                    if cache_position is not None:
                        attn_kwargs['cache_position'] = cache_position
                    if shared_layout is not None:
                        attn_kwargs['twinkle_shared_prefix_layout'] = shared_layout
                    hidden_states = layer.linear_attn(**attn_kwargs)
                    hidden_states = residual + hidden_states

                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states)
                    if isinstance(hidden_states, tuple):
                        hidden_states, _ = hidden_states
                    hidden_states = residual + hidden_states
                    return hidden_states

                decoder_layer_cls.forward = decoder_forward
                decoder_layer_cls._twinkle_padding_free_cu_seqlens_patched = True

            if not getattr(gated_delta_net_cls, '_twinkle_padding_free_gdn_patched', False):
                origin_forward = gated_delta_net_cls.forward

                @wraps(origin_forward)
                def forward(
                    mod,
                    hidden_states: torch.Tensor,
                    *args,
                    cu_seq_lens_q: Optional[torch.Tensor] = None,
                    _origin_forward=origin_forward,
                    **extra_kwargs,
                ):
                    shared_layout = extra_kwargs.pop('twinkle_shared_prefix_layout', None)
                    if shared_layout is not None:
                        from .gdn_shared_prefix import shared_gdn_forward, varlen_gdn_forward
                        if not isinstance(shared_layout, tuple):
                            return varlen_gdn_forward(mod, hidden_states, shared_layout)

                        return shared_gdn_forward(mod, hidden_states, shared_layout)
                    if cu_seq_lens_q is not None and getattr(type(mod), '_twinkle_sp_linear_patched', False):
                        from twinkle.model.transformers.strategy.sequence_parallel import _attention_context
                        from twinkle.model.transformers.strategy.sequence_parallel.linear_attention_sp import \
                            _sp_is_enabled

                        context = (
                            extra_kwargs['sequence_parallel_context']
                            if 'sequence_parallel_context' in extra_kwargs else _attention_context(mod))
                        if _sp_is_enabled(context):
                            cu_seq_lens_q = None  # SP owns packed metadata.
                    if cu_seq_lens_q is None:
                        return call_with_supported_kwargs(
                            _origin_forward,
                            mod,
                            hidden_states,
                            *args,
                            **extra_kwargs,
                        )
                    return _patch_gdn_kernels_for_cu_seqlens(
                        mod,
                        cu_seqlens=cu_seq_lens_q,
                        origin_forward=_origin_forward,
                        forward_args=(hidden_states, *args),
                        forward_kwargs={
                            'cu_seq_lens_q': cu_seq_lens_q,
                            **extra_kwargs,
                        },
                    )

                gated_delta_net_cls.forward = forward
                gated_delta_net_cls._twinkle_padding_free_gdn_patched = True

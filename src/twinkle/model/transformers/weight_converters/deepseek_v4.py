# Copyright (c) ModelScope Contributors. All rights reserved.
"""Export Transformers DeepSeek-V4 tensors in the layouts vLLM-Ascend loads."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

from .base import ExpertAdapterLayout, WeightConverter

# HF 5.14 flattens both the indexer and its compressor into one runtime
# module. Its reverse prefix rules alone cannot recover the release layout.
_INDEXER_RELEASE_KEYS = {
    'kv_proj.weight': 'compressor.wkv.weight',
    'gate_proj.weight': 'compressor.wgate.weight',
    'kv_norm.weight': 'compressor.norm.weight',
    'position_bias': 'compressor.ape',
    'q_b_proj.weight': 'wq_b.weight',
    'scorer.weights_proj.weight': 'weights_proj.weight',
}

# The attention projections vLLM-Ascend calls as modules, so that its LoRA wrapper takes part in
# the forward. The other projections hand their weight straight to a fused operator.
ATTENTION_ADAPTER_MODULES = {
    'q_a_proj': 'wq_a',
    'q_b_proj': 'wq_b',
    'kv_proj': 'wkv',
    'o_b_proj': 'wo_b',
}
_ATTENTION_ADAPTER = re.compile(r'^((?:model\.)?layers\.\d+\.self_attn\.)(' + '|'.join(ATTENTION_ADAPTER_MODULES)
                                + r')$')
_EXPERT_ADAPTER = re.compile(r'^((?:model\.)?layers\.\d+\.mlp\.experts)((?:\.base_layer)*)$')
# vLLM names the fused expert adapters after PEFT's nesting of two ``target_parameters``.
_EXPERT_ADAPTER_SUFFIX = {'gate_up_proj': '.base_layer', 'down_proj': ''}
_LORA_LEAF = re.compile(r'^(.+)\.(lora_[AB])\.weight$')


def _checkpoint_origin_names(model_dir, mapping):
    """Invert load-time renames over safetensors headers, without loading any weights."""
    from safetensors import safe_open
    from transformers.core_model_loading import WeightRenaming, rename_source_key

    if not model_dir:
        return {}
    index = Path(model_dir) / 'model.safetensors.index.json'
    single = Path(model_dir) / 'model.safetensors'
    if index.is_file():
        keys = json.loads(index.read_text())['weight_map']
    elif single.is_file():
        with safe_open(str(single), framework='pt') as checkpoint:
            keys = checkpoint.keys()
    else:
        return {}

    renames = [rule for rule in mapping if isinstance(rule, WeightRenaming)]
    origins = {}
    aliases = {'gate_proj': 'w1', 'up_proj': 'w3', 'down_proj': 'w2'}
    for origin in keys:
        key = origin.removeprefix('model.')
        runtime, _ = rename_source_key(key, renames, [])
        if '.mlp.experts.' in runtime and runtime.endswith('.weight'):
            prefix, projection, suffix = runtime.rsplit('.', 2)
            runtime = f'{prefix}.{aliases.get(projection, projection)}.{suffix}'
        if runtime in origins:
            raise ValueError(f'Ambiguous DeepSeek-V4 weights {origin} and {origins[runtime]} for {runtime}')
        origins[runtime] = origin
    return origins


def _receiver_parameter_name(name: str) -> str:
    """The parameter a release checkpoint key is loaded into by vLLM-Ascend's ``load_weights``."""
    if not name.startswith('model'):
        name = f'model.{name}'
    if 'model.head.' in name and 'model.lm_head.' not in name:
        name = name.replace('model.head.', 'lm_head.')
    name = name.replace('model.lm_head.', 'lm_head.')
    if 'embed.' in name and 'embed_token.' not in name:
        name = name.replace('embed.', 'embed_tokens.')
    if 'attn' in name and 'self_attn' not in name:
        name = name.replace('.attn.', '.self_attn.')
    return (name.replace('.ffn.',
                         '.mlp.').replace('.ffn_norm.',
                                          '.post_attention_layernorm.').replace('.attn_norm.', '.input_layernorm.'))


def _with_base_layer(name: str) -> str | None:
    for leaf in ('.weight', '.bias'):
        if name.endswith(leaf):
            return f'{name[:-len(leaf)]}.base_layer{leaf}'
    return None


class DeepSeekV4AscendWeightConverter(WeightConverter):
    """Restore the unquantized DeepSeek release keys consumed by vLLM-Ascend.

    Base weights go out under release checkpoint names: the receiver's ``load_weights`` maps them
    to its modules. Adapters go out under the receiver's module names: vLLM resolves a LoRA tensor
    by module name and this model declares no name mapper.
    """

    @classmethod
    def supports_config(cls, config) -> bool:
        return (not getattr(config, 'quantization_config', None)
                and getattr(config, 'expert_dtype', None) not in ('fp4', 'fp8'))

    def __init__(self, config, model_dir):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        mapping = get_checkpoint_conversion_mapping('deepseek_v4')
        if not mapping:
            raise RuntimeError('Transformers must provide the DeepSeek-V4 checkpoint conversion mapping.')
        self.context = SimpleNamespace(config=config, _weight_conversions=mapping)
        self.origins = _checkpoint_origin_names(model_dir, mapping)

    def adapter_layouts(self, model):
        return {
            name.removeprefix('base_model.model.'):
            ExpertAdapterLayout(module.parameter_name, self.context.config.n_routed_experts,
                                module._did_swap_in_out_features)
            for name, module in model.named_modules() if hasattr(module, 'parameter_name')
        }

    # ── base ─────────────────────────────────────────────────────────────────

    def convert_base(self, weights, *, receiver_keys=None, expert_shards=None):
        receiver_keys = receiver_keys if isinstance(receiver_keys, (set, frozenset)) else set(receiver_keys or ())
        for name, tensor in self._release_weights(weights, expert_shards):
            yield self._receiver_base_name(name, receiver_keys), tensor

    @staticmethod
    def _receiver_base_name(name: str, receiver_keys) -> str:
        """Address the frozen weight under a LoRA wrapper when that is the only one the receiver has."""
        if not receiver_keys or '.experts.' in name:
            # Expert tensors keep their checkpoint names: the receiver's expert loader maps them.
            return name
        wrapped = _with_base_layer(name)
        if wrapped is None:
            return name
        if _receiver_parameter_name(name) in receiver_keys or _receiver_parameter_name(wrapped) not in receiver_keys:
            return name
        return wrapped

    def _release_weights(self, weights, expert_shards):
        from transformers.core_model_loading import revert_weight_conversion

        for name, tensor in weights:
            key = name.removeprefix('model.')
            origin = self.origins.get(key)
            if key.endswith(('.mlp.experts.gate_up_proj', '.mlp.experts.down_proj')):
                layer, projection = key.rsplit('.mlp.experts.', 1)
                gate_up = projection == 'gate_up_proj'
                if tensor.ndim != 3 or (gate_up and tensor.shape[1] % 2):
                    raise ValueError(f'Unexpected fused expert shape {tuple(tensor.shape)} for {name}')
                # FSDP has gathered [E, 2I, H] or [E, H, I]. Yield storage views so
                # splitting experts needs no second layer-sized allocation on NPU.
                shards = expert_shards(tensor) if expert_shards is not None else ((0, tensor), )
                for start, shard in shards:
                    for expert, matrix in enumerate(shard.unbind(0), start=start):
                        parts = zip(('w1', 'w3'), matrix.chunk(2, dim=0), strict=True) if gate_up else [('w2', matrix)]
                        for part, value in parts:
                            suffix = f'experts.{expert}.{part}.weight'
                            yield self.origins.get(f'{layer}.mlp.{suffix}', f'{layer}.ffn.{suffix}'), value
            elif origin and origin.removeprefix('model.') != key:
                yield origin, tensor
            elif key.endswith('.self_attn.kv_norm.weight'):
                # Without an index HF's reverse compressor norm rule is ambiguous.
                yield key.replace('.self_attn.', '.attn.'), tensor
            else:
                layer, indexer, leaf = key.partition('.self_attn.compressor.indexer.')
                if indexer and leaf in _INDEXER_RELEASE_KEYS:
                    yield f'{layer}.attn.indexer.{_INDEXER_RELEASE_KEYS[leaf]}', tensor
                else:
                    yield from revert_weight_conversion(self.context, {key: tensor}).items()

    # ── adapter ──────────────────────────────────────────────────────────────

    def convert_adapter(self, weights, *, receiver_keys=None, expert_adapters=None):
        receiver_keys = receiver_keys if isinstance(receiver_keys, (set, frozenset)) else set(receiver_keys or ())
        expert_adapters = expert_adapters or {}
        pending = {}
        for name, tensor in weights:
            leaf = _LORA_LEAF.match(name.removeprefix('base_model.model.'))
            if leaf is None:
                raise ValueError(f'vLLM-Ascend cannot apply the DeepSeek-V4 adapter tensor {name}: only LoRA A/B '
                                 'weights are published.')
            module, side = leaf.groups()
            attention = _ATTENTION_ADAPTER.match(module)
            if attention is not None:
                target = attention.group(1) + ATTENTION_ADAPTER_MODULES[attention.group(2)]
                self._require_receiver_module(target, name, receiver_keys)
                yield f'{target}.{side}.weight', tensor
                continue
            expert = _EXPERT_ADAPTER.match(module)
            if expert is None:
                raise ValueError(
                    f'vLLM-Ascend does not apply LoRA to the DeepSeek-V4 module of {name}. Publishable targets are '
                    f'the self_attn projections {sorted(ATTENTION_ADAPTER_MODULES)} and the routed experts '
                    f'{sorted(_EXPERT_ADAPTER_SUFFIX)}.')
            pair = pending.setdefault(module, {})
            pair[side] = tensor
            if len(pair) == 2:
                del pending[module]
                layout = expert_adapters.get(module)
                if layout is None:
                    raise ValueError(f'No ParamWrapper layout was given for the expert adapter {module}; its '
                                     'orientation cannot be read from tensor shapes.')
                if layout.parameter_name not in _EXPERT_ADAPTER_SUFFIX:
                    raise ValueError(f'vLLM-Ascend has no fused expert LoRA for {module}.{layout.parameter_name}.')
                target = expert.group(1) + _EXPERT_ADAPTER_SUFFIX[layout.parameter_name]
                self._require_receiver_module(expert.group(1), name, receiver_keys)
                lora_a, lora_b = self._fused_expert_adapter(module, pair['lora_A'], pair['lora_B'], layout)
                yield f'{target}.lora_A.weight', lora_a
                yield f'{target}.lora_B.weight', lora_b
        if pending:
            raise ValueError(f'Expert adapters without both lora_A and lora_B: {sorted(pending)}')

    @staticmethod
    def _require_receiver_module(module: str, source: str, receiver_keys) -> None:
        if receiver_keys and not any(key.startswith(f'{module}.') for key in receiver_keys):
            raise ValueError(f'The receiver has no module {module} for the adapter tensor {source}.')

    @staticmethod
    def _fused_expert_adapter(module, lora_a, lora_b, layout):
        """PEFT ``[r*E, peft_in]`` / ``[peft_out, r*E]`` to vLLM's ``[r*E, in]`` / ``[out, r*E]``.

        Both sides order ``lora_A`` rows as ``e*r + j`` and ``lora_B`` columns as ``j*E + e``.
        """
        experts = layout.num_experts
        if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_a.shape[0] != lora_b.shape[1] or lora_a.shape[0] % experts:
            raise ValueError(f'Unexpected expert adapter shapes {tuple(lora_a.shape)} and {tuple(lora_b.shape)} '
                             f'for {module} with {experts} experts.')
        if layout.swapped:
            return lora_a, lora_b
        rank = lora_a.shape[0] // experts
        # PEFT read [E, out, in] as [E, in, out]: its A spans the output features and its B the input ones.
        fused_a = lora_b.reshape(lora_b.shape[0], rank, experts).permute(2, 1, 0).reshape(experts * rank, -1)
        fused_b = lora_a.reshape(experts, rank, -1).permute(2, 1, 0).reshape(lora_a.shape[1], rank * experts)
        return fused_a.contiguous(), fused_b.contiguous()

    def convert_adapter_config(self, peft_config: dict) -> dict:
        config = dict(peft_config)
        if config.get('target_parameters'):
            config['twinkle_fused_expert_lora'] = True
        targets = config.get('target_modules')
        if isinstance(targets, str):
            # A full-path pattern: rename the module leaves it spells out.
            for source, target in ATTENTION_ADAPTER_MODULES.items():
                targets = re.sub(rf'(?<![A-Za-z0-9_]){source}(?![A-Za-z0-9_])', target, targets)
            config['target_modules'] = targets
        elif targets is not None:
            renamed = []
            for entry in targets:
                head, _, leaf = entry.rpartition('.')
                leaf = ATTENTION_ADAPTER_MODULES.get(leaf, leaf)
                renamed.append(f'{head}.{leaf}' if head else leaf)
            config['target_modules'] = sorted(set(renamed))
        return config

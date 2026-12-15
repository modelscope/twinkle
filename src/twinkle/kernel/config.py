# Copyright (c) ModelScope Contributors. All rights reserved.
"""Built-in default mapping: target -> replacement (KernelChoice).

Pure data: no transformers / torch_npu / liger_kernel imports, no side effects; targets are
dotted-path strings. A user mapping fully replaces this config (copy + override), it is not
incremental; this dict must not be mutated in place at runtime.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .registry import KernelChoice

# ── Qwen families (npu first, liger fallback) ──────────────────────────
# (module, rms_cls, mlp_classes, extra_rms_classes)
_QWEN_DENSE = [
    ('transformers.models.qwen2.modeling_qwen2', 'Qwen2RMSNorm', ['Qwen2MLP'], []),
    ('transformers.models.qwen3.modeling_qwen3', 'Qwen3RMSNorm', ['Qwen3MLP'], []),
    ('transformers.models.qwen2_5_vl.modeling_qwen2_5_vl', 'Qwen2_5_VLRMSNorm', ['Qwen2MLP', 'Qwen2_5_VLMLP'], []),
    ('transformers.models.qwen3_5.modeling_qwen3_5', 'Qwen3_5RMSNorm', ['Qwen3_5MLP'], ['Qwen3_5VisionRMSNorm']),
]
# (module, rms_cls, mlp_cls, experts_cls, block_cls)
_QWEN_MOE = [
    ('transformers.models.qwen3_moe.modeling_qwen3_moe', 'Qwen3MoeRMSNorm', 'Qwen3MoeMLP', 'Qwen3MoeExperts',
     'Qwen3MoeSparseMoeBlock'),
    ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeRMSNorm', 'Qwen3_5MoeMLP', 'Qwen3_5MoeExperts',
     'Qwen3_5MoeSparseMoeBlock'),
    ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextRMSNorm', 'Qwen4MoeTextMLP',
     'Qwen4MoeTextExperts', 'Qwen4MoeTextSparseMoeBlock'),
]
# qwen3_5 / qwen4_moe Gated RMSNorm (forward-level replacement, no liger impl)
_QWEN_GATED_RMS = {
    'transformers.models.qwen3_5.modeling_qwen3_5': 'Qwen3_5GatedRMSNorm',
    'transformers.models.qwen3_5_moe.modeling_qwen3_5_moe': 'Qwen3_5MoeGatedRMSNorm',
    'transformers.models.qwen4_moe.modeling_qwen4_moe': 'Qwen4MoeTextRMSNormGated',
}
# Qwen3.5 / Qwen4-MoE use partial RoPE (and Qwen4-MoE calls apply_rotary_pos_emb with k=None
# in its QSA indexer); liger's full-rotation impl is incompatible -> ('npu',) only.
_QWEN_ROPE_NPU_ONLY = (
    'transformers.models.qwen3_5.modeling_qwen3_5',
    'transformers.models.qwen3_5_moe.modeling_qwen3_5_moe',
    'transformers.models.qwen4_moe.modeling_qwen4_moe',
)
# Qwen4MoeTextRMSNorm supports optional `group_size` (used in PLE and GatedResidual) alongside
# zero-centered (1 + weight) scaling; liger does not support grouped RMSNorm -> ('npu',) only.
_QWEN_RMS_NPU_ONLY = ('transformers.models.qwen4_moe.modeling_qwen4_moe', )
# GLM4 uses interleaved rotate_half (0::2 / 1::2 pairs); npu_apply_rotary_pos_emb uses half-split
# rotation -> keep GLM4 rotary off the NPU half-mode path.
_GLM4_ROPE_EXCLUDED_NPU = ('transformers.models.glm4.modeling_glm4', )
# transformers' modeling_internvl only exposes InternVLVisionRMSNorm / InternVLVisionMLP (fc1/fc2);
# keep unverified InternVL text symbols liger-only until an upstream contract exists.
_LLAMA_NPU_EXCLUDED = ('transformers.models.internvl.modeling_internvl', )

# ── llama families x8 (npu first, liger fallback; glm4 rotary & internvl exclude npu) ─
_LLAMA_STYLE = [
    ('transformers.models.llama.modeling_llama', 'LlamaRMSNorm', 'LlamaMLP'),
    ('transformers.models.mistral.modeling_mistral', 'MistralRMSNorm', 'MistralMLP'),
    ('transformers.models.mixtral.modeling_mixtral', 'MixtralRMSNorm', 'MixtralBlockSparseTop2MLP'),
    ('transformers.models.phi3.modeling_phi3', 'Phi3RMSNorm', 'Phi3MLP'),
    ('transformers.models.glm4.modeling_glm4', 'Glm4RMSNorm', 'Glm4MLP'),
    ('transformers.models.olmo2.modeling_olmo2', 'Olmo2RMSNorm', 'Olmo2MLP'),
    ('transformers.models.granite.modeling_granite', 'GraniteRMSNorm', 'GraniteMLP'),
    ('transformers.models.internvl.modeling_internvl', 'InternVLRMSNorm', 'InternVLMLP'),
]

# ── gemma families x4 (npu first, liger fallback: rms_norm + geglu) ─────
_GEMMA_STYLE = [
    ('transformers.models.gemma.modeling_gemma', 'GemmaRMSNorm', 'GemmaMLP'),
    ('transformers.models.gemma2.modeling_gemma2', 'Gemma2RMSNorm', 'Gemma2MLP'),
    ('transformers.models.gemma3.modeling_gemma3', 'Gemma3RMSNorm', 'Gemma3MLP'),
    ('transformers.models.gemma4.modeling_gemma4', 'Gemma4RMSNorm', 'Gemma4TextMLP'),
]


def _rope_backends(module: str) -> tuple[str, ...]:
    return ('npu', ) if module in _QWEN_ROPE_NPU_ONLY else ('npu', 'liger')


def _build() -> dict[Any, Any]:
    cfg: dict[Any, Any] = {}

    # Qwen dense：rms_norm / rotary / swiglu
    for mod, rms, mlps, extra_rms in _QWEN_DENSE:
        cfg[f'{mod}.{rms}'] = KernelChoice(op='rms_norm', backends=('npu', 'liger'))
        for extra in extra_rms:
            cfg[f'{mod}.{extra}'] = KernelChoice(op='rms_norm', backends=('npu', 'liger'))
        cfg[f'{mod}.apply_rotary_pos_emb'] = KernelChoice(op='rotary', backends=_rope_backends(mod))
        for mlp in mlps:
            cfg[f'{mod}.{mlp}.forward'] = KernelChoice(op='swiglu', backends=('npu', 'liger'))

    # Qwen MoE: dense trio + moe_experts / moe_block
    # moe_experts default chain ('npu',): liger's LigerExperts replacement only applies when
    # explicitly chosen by the user; it never blocks the npu CANN grouped-matmul fast path.
    for mod, rms, mlp, experts, block in _QWEN_MOE:
        rms_backends = ('npu', ) if mod in _QWEN_RMS_NPU_ONLY else ('npu', 'liger')
        cfg[f'{mod}.{rms}'] = KernelChoice(op='rms_norm', backends=rms_backends)
        cfg[f'{mod}.apply_rotary_pos_emb'] = KernelChoice(op='rotary', backends=_rope_backends(mod))
        cfg[f'{mod}.{mlp}.forward'] = KernelChoice(op='swiglu', backends=('npu', 'liger'))
        cfg[f'{mod}.{experts}.forward'] = KernelChoice(op='moe_experts', backends=('npu', ))
        cfg[f'{mod}.{block}.forward'] = KernelChoice(op='moe_block', backends=('npu', ))

    # Qwen gated rms_norm (npu only)
    for mod, gated in _QWEN_GATED_RMS.items():
        cfg[f'{mod}.{gated}.forward'] = KernelChoice(op='gated_rms_norm', backends=('npu', ))

    # Qwen2.5-VL multimodal rope (npu only)
    cfg['transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb'] = KernelChoice(
        op='multimodal_rotary', backends=('npu', ))

    # llama families x3 ops, gemma families x2 ops (npu first, liger fallback)
    for mod, rms, mlp in _LLAMA_STYLE:
        if mod in _LLAMA_NPU_EXCLUDED:
            cfg[f'{mod}.{rms}'] = KernelChoice(op='rms_norm', backends=('liger', ))
            cfg[f'{mod}.apply_rotary_pos_emb'] = KernelChoice(op='rotary', backends=('liger', ))
            cfg[f'{mod}.{mlp}.forward'] = KernelChoice(op='swiglu', backends=('liger', ))
            continue
        cfg[f'{mod}.{rms}'] = KernelChoice(op='rms_norm', backends=('npu', 'liger'))
        rope_backends = ('liger', ) if mod in _GLM4_ROPE_EXCLUDED_NPU else ('npu', 'liger')
        cfg[f'{mod}.apply_rotary_pos_emb'] = KernelChoice(op='rotary', backends=rope_backends)
        cfg[f'{mod}.{mlp}.forward'] = KernelChoice(op='swiglu', backends=('npu', 'liger'))
    for mod, rms, mlp in _GEMMA_STYLE:
        cfg[f'{mod}.{rms}'] = KernelChoice(op='rms_norm', backends=('npu', 'liger'))
        cfg[f'{mod}.{mlp}.forward'] = KernelChoice(op='geglu', backends=('npu', 'liger'))

    # logical target: handled by a custom installer (never resolved by the generic replacer)
    cfg['sdpa'] = KernelChoice(op='sdpa_attention', backends=('npu', ))
    cfg['fla'] = KernelChoice(op='fla', backends=('npu', ))

    # DeepSeek-V4 SAS + LI (lazy: op registration + C++ JIT + try/except fallback)
    _dsv4 = 'transformers.models.deepseek_v4.modeling_deepseek_v4'
    cfg[f'{_dsv4}.DeepseekV4Attention.forward'] = KernelChoice(op='dsv4_attention', backends=('npu', ))
    cfg[f'{_dsv4}.DeepseekV4Indexer.forward'] = KernelChoice(op='dsv4_indexer', backends=('npu', ))
    cfg[f'{_dsv4}.DeepseekV4CSACompressor.forward'] = KernelChoice(op='dsv4_csa_compressor', backends=('npu', ))
    return cfg


DEFAULT_KERNEL_CONFIG = _build()


def select_kernel_ops(ops: Iterable[str]) -> dict[Any, KernelChoice]:
    """The ``DEFAULT_KERNEL_CONFIG`` entries whose op is in ``ops`` (e.g. ``['fla']``).

    Each op's own availability check decides the platform it applies to, so an op unavailable
    on the current device keeps the original implementation when the result is kernelized.
    Raises ``ValueError`` for an op name no default entry uses.
    """
    ops = set(ops)
    known = {choice.op for choice in DEFAULT_KERNEL_CONFIG.values()}
    unknown = ops - known
    if unknown:
        raise ValueError(f'Unknown kernel ops {sorted(unknown)}; choose from {sorted(known)}.')
    return {target: choice for target, choice in DEFAULT_KERNEL_CONFIG.items() if choice.op in ops}

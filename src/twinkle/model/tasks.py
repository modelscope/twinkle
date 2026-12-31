# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-side behaviour of each forward task: one class per task.

The cross-layer data contract stays in ``twinkle.processor.tasks`` (processor cannot import
model); this module adds the per-backend forward context and the readout-head lifecycle.
"""

import contextlib
from typing import ClassVar, Optional

from twinkle.processor.tasks import TASKS
from twinkle.processor.tasks import TaskSpec as TaskRow

__all__ = [
    'TaskSpec', 'get_task_spec_obj', 'TASK_SPECS', 'HEAD_MODULE_NAMES', 'NATIVE_HEAD_MODULE_NAMES',
    'ALL_HEAD_MODULE_NAMES', 'has_native_classification_head', 'head_state_prefixes', 'native_classification_head_spec'
]

#: Dual mount names for the shared head module (``task_head`` readout, ``scoring_head`` legacy);
#: ``state_dict`` emits both, so stripping head keys must filter on this whole tuple.
HEAD_MODULE_NAMES = ('task_head', 'scoring_head')

#: Names a model's own classification head may carry. A seq_cls / reranker run rides that head
#: (peft ``modules_to_save``) instead of an attached readout head.
NATIVE_HEAD_MODULE_NAMES = ('score', 'classifier', 'output_layer')

#: Every module name a trained readout head is stored under: the native family head names plus the
#: attached-head mount names. The one set the save/load key convention recognizes
#: (``split_head_adapter_key`` in ``twinkle.model.base``).
ALL_HEAD_MODULE_NAMES = frozenset(NATIVE_HEAD_MODULE_NAMES) | frozenset(HEAD_MODULE_NAMES)


def has_native_classification_head(model) -> bool:
    """Whether the model builds its own classification head, so no readout head is attached."""
    return any(getattr(model, name, None) is not None for name in NATIVE_HEAD_MODULE_NAMES)


_NATIVE_HEAD_SPEC_CACHE: dict = {}


def native_classification_head_spec(config) -> Optional[dict]:
    """The family's own classification head as ``{'name', 'bias'}``, or ``None`` when transformers
    maps no ``*ForSequenceClassification`` class for this config (the generation-class fallback that
    rides an attached readout head).

    Generic across families: resolve the Auto seq_cls class for ``config.model_type``, build it
    weightless, and read which standard head name is a Linear and whether it carries a bias. An
    attached head built from this spec is key- and shape-identical to the native ``modules_to_save``
    head, so local-native and remote-attached checkpoints interchange. ``None`` means the attached
    head keeps its own default (``classifier`` with bias).

    Resolved once per distinct config: the resolution constructs the whole seq_cls class, which is
    too expensive to repeat for every adapter of a multi-tenant host or every webui preview.
    """
    from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES

    model_type = getattr(config, 'model_type', None)
    if model_type is None or model_type not in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES:
        return None
    try:
        key = (type(config).__name__, config.to_json_string())
    except Exception:
        # A config that cannot be serialized still resolves; it just is not cached.
        return _resolve_native_head_spec(config)
    if key not in _NATIVE_HEAD_SPEC_CACHE:
        _NATIVE_HEAD_SPEC_CACHE[key] = _resolve_native_head_spec(config)
    return _NATIVE_HEAD_SPEC_CACHE[key]


def _resolve_native_head_spec(config) -> Optional[dict]:
    import torch.nn as nn
    from accelerate import init_empty_weights
    from transformers import AutoModelForSequenceClassification

    try:
        with init_empty_weights(include_buffers=False):
            model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=True)
    except Exception:
        return None
    for name in NATIVE_HEAD_MODULE_NAMES:
        module = getattr(model, name, None)
        if isinstance(module, nn.Linear):
            return {'name': name, 'bias': module.bias is not None}
    return None


def head_state_prefixes(model) -> tuple:
    """Which of ``HEAD_MODULE_NAMES`` this model actually mounts a head under (``()`` if
    headless). Use this, not a hardcoded prefix, when stripping head keys from a merged /
    exported state dict; a list of Megatron chunks is unioned."""
    if isinstance(model, (list, tuple)):
        seen = []
        for chunk in model:
            for name in head_state_prefixes(chunk):
                if name not in seen:
                    seen.append(name)
        return tuple(seen)
    return tuple(name for name in HEAD_MODULE_NAMES if getattr(model, name, None) is not None)


class TaskSpec:
    """Model-side behaviour of one forward task; the data contract lives in
    ``twinkle.processor.tasks``."""

    #: registry name; ``TASK_SPECS`` keys must equal ``TASKS`` keys exactly.
    task_name: ClassVar[str]

    @classmethod
    def row(cls) -> TaskRow:
        """The task's data contract from the processor-level registry."""
        return TASKS[cls.task_name]

    # --- per-forward context, one method per backend -------------------------------------
    # Patch modules carry conditional / heavyweight deps; import them inside the overrides only.

    def transformers_context(self, model, template=None):
        """The per-forward Patch context this task needs on the transformers backend."""
        raise NotImplementedError(
            f'{type(self).__name__}.transformers_context is not implemented: a task newly supported by '
            'this backend must state its context here explicitly (a patch, or nullcontext).')

    def megatron_context(self, model):
        """The per-forward Patch context this task needs on the megatron backend."""
        raise NotImplementedError(
            f'{type(self).__name__}.megatron_context is not implemented: a task newly supported by '
            'this backend must state its context here explicitly (a patch, or nullcontext).')

    # --- component (head) lifecycle; readout tasks carry one ------------------------------
    # Task-independent rules inherited by every readout task; only WHICH head is built differs.

    def head_of(self, model):
        """The model's single attached head for this task; raises when a readout task runs
        on a model that carries no head."""
        head = getattr(model, 'task_head', None)
        if head is None:
            raise ValueError(f'task {self.task_name!r} declares readout kinds {list(self.row().readout)} but the '
                             'model carries no task_head: attach one (the task loader at build time, '
                             'task_head_loader, or a multi-LoRA head slot); the transformers-only '
                             'task_forward families are rejected by their loader at build time.')
        return head

    def head_for(self, model, adapter_name=None):
        """The head for ONE call: the per-adapter dictionary first, the single attached head
        as fallback. Per-adapter heads resolve STRICTLY (the dictionary counts even when empty):
        an adapter without its own head raises instead of borrowing one and polluting gradients."""
        heads = getattr(model, 'task_heads', None)
        if heads is not None:
            if adapter_name not in heads:
                raise ValueError(f'adapter {adapter_name!r} carries no {self.task_name} task_head; bind one when '
                                 'the adapter is added (task= on add_adapter_to_model, or task_head_loader) or '
                                 'train it as an adapter of another task.')
            return heads[adapter_name]
        return self.head_of(model)

    def carries_task_head(self, model) -> bool:
        """Whether THIS model carries the task's attachable head (per-adapter dictionary or
        single head). The dictionary counts even when empty: a multi-LoRA host has no in-model
        fallback, so its readout must resolve through it and fail loudly."""
        if isinstance(model, (list, tuple)):  # megatron chunks
            return any(self.carries_task_head(chunk) for chunk in model)
        return (getattr(model, 'task_heads', None) is not None or getattr(model, 'task_head', None) is not None)

    @staticmethod
    def align_head(model, head):
        """Move the head onto the model's device and dtype policy: ``keep_fp32`` heads stay
        fp32, the rest follow the output embeddings' dtype."""
        output_embeddings = model.get_output_embeddings() if hasattr(model, 'get_output_embeddings') else None
        ref_weight = getattr(output_embeddings, 'weight', None)
        if ref_weight is None:
            ref_weight = next((p for p in model.parameters()), None)
        if ref_weight is not None:
            if getattr(head, 'keep_fp32', False):
                head = head.to(device=ref_weight.device)
            else:
                head = head.to(device=ref_weight.device, dtype=ref_weight.dtype)
        return head

    def attach_transformers(self, model, head) -> None:
        """Attach the head for the forward-layer readout dispatch (no forward patching),
        under both ``HEAD_MODULE_NAMES``."""
        head = self.align_head(model, head)
        for name in HEAD_MODULE_NAMES:
            setattr(model, name, head)
        if getattr(head, 'needs_output_embeddings', False):
            head.set_output_embeddings(model.get_output_embeddings())

    def place_megatron_head(self, head, chunk):
        """Move a freshly built head onto the mcore chunk's device, matching the backbone's
        dtype unless the head declares ``keep_fp32`` (such heads upcast inputs themselves)."""
        from twinkle import Platform
        core = chunk
        while hasattr(core, 'module'):  # down past DDP / Float16Module, same as attach
            core = core.module
        if getattr(head, 'keep_fp32', False):
            return head.to(Platform.get_local_device())
        backbone_dtype = next((p.dtype for p in core.parameters()), None)
        if backbone_dtype is None:
            return head.to(Platform.get_local_device())
        return head.to(device=Platform.get_local_device(), dtype=backbone_dtype)

    def attach_megatron(self, chunk, head) -> None:
        """Attach to the mcore model itself, not the MegatronModel wrapper: only parameters
        on the model chunks enter the mcore optimizer and ride the DDP / mixed-precision wrap."""
        head = self.place_megatron_head(head, chunk)
        core = chunk
        while hasattr(core, 'module'):  # down to the mcore model, past DDP / Float16Module
            core = core.module
        for name in HEAD_MODULE_NAMES:  # the same dual mount as the transformers backend
            setattr(core, name, head)

    def reactivate(self, model) -> None:
        """Re-enable the head after a peft wrap froze it (peft's mark-only-adapters sweep
        covers the head's module). fp16 storage upcasts to fp32; bf16 rides. Matches every
        mount name: ``named_parameters`` dedups the dual-mounted head to its first name."""
        import torch
        for name, param in model.named_parameters():
            if not any(head_name in name for head_name in HEAD_MODULE_NAMES):
                continue
            if not param.requires_grad:
                param.requires_grad_(True)
            if param.dtype == torch.float16:
                param.data = param.data.to(torch.float32)

    def build_head(self, config, num_labels=None):
        """Build this task's STANDARD head (overridden by the seq_cls family); the decision
        families rebuild theirs from a shipped loader NAME, so this base raises for them."""
        raise NotImplementedError(
            f'{type(self).__name__} has no standard head; the decision families build theirs from '
            'the family loader (task_head_loader).')


def _nullcontext(model, template=None):
    return contextlib.nullcontext()


#: The no-patch context, shared as a staticmethod so subclasses can state it declaratively:
#: ``transformers_context = _no_patch`` / ``megatron_context = _no_patch``.
_no_patch = staticmethod(_nullcontext)


class CausalLM(TaskSpec):
    # Skipping the lm_head GEMM for Liger fused-linear losses is not a task: it is a per-forward
    # decision keyed on the active loss (TransformersModel._fused_lm_head_context).
    task_name = 'causal_lm'
    transformers_context = _no_patch
    megatron_context = _no_patch


class SeqCls(TaskSpec):
    """The classification-head tasks (seq_cls / reranker / value), dual-path per backend:
    a model carrying an ATTACHED head reads it out through the forward-layer readout; a model
    that BUILDS the head itself (HF ``*ForSequenceClassification`` / mcore-bridge task_type)
    keeps its legacy path."""

    task_name = 'seq_cls'
    #: labels the head defaults to when the caller passes none (seq_cls demands an explicit
    #: count; reranker / value are single-score heads).
    default_num_labels: ClassVar[Optional[int]] = None
    #: mirrors ``TransformersValuePatch``: value squeezes per-token [B, T]; seq_cls keeps 3D.
    _squeeze_single: ClassVar[bool] = False

    def build_head(self, config, num_labels=None):
        from twinkle.module.head import SeqClsHead
        if num_labels is None:
            num_labels = self.default_num_labels
        if num_labels is None:
            raise ValueError(f'task {self.task_name!r} needs num_labels= to build its head (the config carries '
                             'no label count).')
        hidden_size = getattr(config, 'hidden_size', None)
        if hidden_size is None:
            # Composite checkpoints (Qwen3.5 and other hybrid / VL families) keep the language
            # backbone's width on the nested text_config; the head rides that backbone.
            text_config = getattr(config, 'text_config', None)
            hidden_size = getattr(text_config, 'hidden_size', None) if text_config is not None else None
        if hidden_size is None:
            raise ValueError(f'cannot build a {self.task_name} head: the config has no hidden_size.')
        # Mirror the family's native classification head bias so the attached head's checkpoint is
        # key- and shape-identical to the native modules_to_save head (None spec keeps the default).
        spec = native_classification_head_spec(config)
        bias = spec['bias'] if spec is not None else True
        return SeqClsHead(hidden_size, num_labels, squeeze_single=self._squeeze_single, bias=bias)

    def transformers_context(self, model, template=None):
        if self.carries_task_head(model):
            # The readout hook drives the attached head; no patch.
            return contextlib.nullcontext()
        # Legacy path: skip HF's internal pooling; surface per-token [B, T, num_labels] so the
        # processor's _pool_last_valid_token handles packed/non-packed uniformly.
        from twinkle.patch import apply_context
        from twinkle.patch.transformers_value import TransformersValuePatch
        return apply_context(model, TransformersValuePatch(squeeze_single=self._squeeze_single))

    def megatron_context(self, model):
        if self.carries_task_head(model):
            # Swap the output layer for an identity so the forward_step readout branch sees
            # the last hidden states [b, s, h] instead of vocab logits.
            from twinkle.patch import apply_context
            from twinkle.patch.megatron_emb import MegatronHiddenPassthroughPatch
            return apply_context(model, MegatronHiddenPassthroughPatch())
        # Legacy: mcore-bridge already built the head into the forward; pooling in forward_step.
        return contextlib.nullcontext()


class Reranker(SeqCls):
    task_name = 'reranker'
    default_num_labels = 1


class Embedding(TaskSpec):
    task_name = 'embedding'

    def transformers_context(self, model, template=None):
        # lm_head -> identity + a feature-extraction hook, so downstream pooling can run inside
        # InputProcessor.postprocess_outputs(task='embedding', ...).
        from twinkle.patch import apply_context
        from twinkle.patch.transformers_emb import TransformersEmbeddingPatch
        return apply_context(model, TransformersEmbeddingPatch())

    def megatron_context(self, model):
        # The output_layer -> identity swap (with TP/SP gather), pooling to [n_seqs, hidden].
        from twinkle.patch import apply_context
        from twinkle.patch.megatron_emb import MegatronEmbeddingPatch
        return apply_context(model, MegatronEmbeddingPatch())


class GenerativeReranker(TaskSpec):
    task_name = 'generative_reranker'

    def transformers_context(self, model, template=None):
        from twinkle.patch import apply_context
        from twinkle.patch.transformers_reranker import TransformersGenerativeRerankerPatch
        pos_id, neg_id = _resolve_generative_reranker_token_ids(template)
        return apply_context(model, TransformersGenerativeRerankerPatch(pos_id, neg_id))

    megatron_context = _no_patch  # mcore-bridge already builds the head; pooling in forward_step


class Value(SeqCls):
    """PPO critic: a num_labels=1 head whose PER-TOKEN output rides the logits channel
    ([b, s]; PPOValueLoss masks to response tokens)."""

    task_name = 'value'
    default_num_labels = 1
    _squeeze_single = True


class Decision(TaskSpec):
    """The decision (System-1 scoring) readout task: no patch on either backend -- the loader
    installed a load-time custom forward (``task_forward``, transformers only) or an attachable head (``task_head``)
    driven by the forward-layer readout. Its heads are family artifacts rebuilt from the dev
    family loader's NAME (see ``twinkle/module/head.py``)."""

    task_name = 'decision'
    transformers_context = _no_patch
    megatron_context = _no_patch


def _generative_reranker_score(logits, template):
    """Return the positive-minus-negative token logit for a generative reranker."""
    positive, negative = _resolve_generative_reranker_token_ids(template)
    return logits[..., positive:positive + 1] - logits[..., negative:negative + 1]


def _resolve_generative_reranker_token_ids(template):
    """Resolve the positive/negative token ids for a generative reranker from the template tokenizer.

    Defaults to ``yes`` / ``no``, overridable via ``GENERATIVE_RERANKER_POSITIVE_TOKEN`` /
    ``_NEGATIVE_TOKEN`` (the same env vars legacy swift uses) for identical scoring.
    """
    import os
    assert template is not None and getattr(template, 'processor', None) is not None, (
        'generative_reranker needs a template with a tokenizer; call set_template before forwarding.')
    # A multimodal processor wraps its tokenizer (``processor.tokenizer``); the dev Template's
    # ``tokenizer`` property already performs that unwrap, and convert_tokens_to_ids lives on it.
    tokenizer = template.tokenizer if hasattr(template, 'tokenizer') else template.processor
    pos_token = os.environ.get('GENERATIVE_RERANKER_POSITIVE_TOKEN', 'yes')
    neg_token = os.environ.get('GENERATIVE_RERANKER_NEGATIVE_TOKEN', 'no')
    return tokenizer.convert_tokens_to_ids(pos_token), tokenizer.convert_tokens_to_ids(neg_token)


TASK_SPECS = {
    cls.task_name: cls()
    for cls in (CausalLM, SeqCls, Reranker, Embedding, GenerativeReranker, Value, Decision)
}


def get_task_spec_obj(task: Optional[str]) -> TaskSpec:
    """Look up a task's model-side behaviour object; ``None`` means the ``causal_lm`` default."""
    spec = TASK_SPECS.get(task or 'causal_lm')
    if spec is None:
        raise ValueError(f'Unknown task={task!r}; expected one of: {", ".join(sorted(TASK_SPECS))}.')
    if set(TASK_SPECS) != set(TASKS):
        # The behaviour and data registries must cover the SAME task set, else a task with a
        # data row but no behaviour class would silently run down the caller's default.
        raise RuntimeError(f'model.tasks.TASK_SPECS ({sorted(TASK_SPECS)}) and processor.tasks.TASKS ({sorted(TASKS)}) '
                           'cover different task sets; add the missing TaskSpec subclass.')
    return spec

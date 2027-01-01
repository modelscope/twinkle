# Copyright (c) ModelScope Contributors. All rights reserved.
import contextlib
import json
import numpy as np
import os
import random
import re
import time
import torch
import torch.distributed as dist
import transformers
from copy import copy
from dataclasses import dataclass, field
from peft import PeftConfig, PeftModel, get_peft_model
from peft.utils import load_peft_weights
from safetensors.torch import save_file
from torch import GradScaler
from torch.optim import Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.models.auto.auto_factory import _BaseAutoModelClass
from typing import Any, Callable, Dict, List, Literal, Optional, Type, Union, overload

import twinkle
import twinkle.module.optimizer
import twinkle.module.scheduler
from twinkle import DeviceMesh, Platform, remote_class, remote_function
from twinkle.checkpoint_engine import CheckpointEngine
from twinkle.checkpoint_engine.delta.trainer.backends import FSDP2DeltaBackend
from twinkle.checkpoint_engine.delta.trainer.mixin import DeltaTrainerMixin
from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
from twinkle.checkpoint_engine.weight_keys import (add_base_layer_suffix, is_lora_key, normalize_param_name,
                                                   print_weight_example)
from twinkle.data_format import InputFeature, ModelOutput, SampleResponse, SamplingParams, Trajectory
from twinkle.hub import HubOperation
from twinkle.loss import CrossEntropyLoss, Loss
from twinkle.metric import Accuracy, LossMetric, Metric, TrainMetric
from twinkle.model.base import (ModelLoaderProtocol, TrainableModel, set_vision_tower_checkpointing,
                                stage_checkpoint_args, with_head_modules_to_save, write_task_head_checkpoint)
from twinkle.model.micro_batch import (MicroBatchConfig, agree_micro_batch_count, global_loss_normalizer,
                                       merge_micro_batch_outputs, plan_micro_batches, sample_mean_micro_batch_scales,
                                       select_batch, slice_loss_kwargs)
from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
from twinkle.model.state_dict_utils import (convert_checkpoint_keys_to_runtime, is_trainable_tokens_key,
                                            normalize_adapter_keys, verify_saved_checkpoint_keys)
from twinkle.model.tasks import HEAD_MODULE_NAMES, get_task_spec_obj, has_native_classification_head
from twinkle.model.transformers.moe import apply_expert_parallel
from twinkle.model.transformers.strategy import AccelerateStrategy, DeepSpeedStrategy, NativeFSDPStrategy
from twinkle.model.transformers.strategy.base import lora_merge_placements
from twinkle.module.optimizer import (GaLoreConfig, MuonConfig, apply_param_groups_spec, create_galore_param_groups,
                                      create_muon_param_groups, resolve_tower_prefixes)
from twinkle.patch import apply_context, apply_patch
from twinkle.perf import timed
from twinkle.processor import InputProcessor, is_precollated, precollated_sample_counts
from twinkle.processor.tasks import get_task_spec
from twinkle.template import Template
from twinkle.template.utils import construct_template
from twinkle.utils import (construct_class, get_logger, prepare_replayed_selective_log_softmax,
                           replayed_selective_log_softmax, selective_log_softmax, torch_util)
from twinkle.utils.framework import Torch
from twinkle.utils.grad_clip import normalize_and_clip_grad_norm
from twinkle.utils.ipc import materialize_transport_kwargs
from twinkle.utils.storage import is_remote_url, to_local, write_dir
from twinkle.utils.trainer_state import dump_trainer_state, load_trainer_state, resume_timeout_s
from twinkle.utils.transformers_utils import (_full_param_shape, convert_weight_keys, ensure_input_embedding_vocab,
                                              filter_from_config_kwargs, revert_weight_chunks, unwrap_tokenizer)

logger = get_logger()

CHECKPOINT_ADAPTER_NAME = 'default'


def _tied_duplicate_names(config, model) -> set:
    """State-dict names repeated because they share one tensor (tie_word_embeddings).

    Keyed off the config (checking nested ``text_config`` too), not runtime storage identity,
    which can be broken mid-run. Drop the head, keep the embedding; walk back over tuner wrapper
    segments (``base_layer`` / ``modules_to_save.<adapter>``) to find the owning module.
    """
    tied = getattr(config, 'tie_word_embeddings', None)
    if tied is None:
        tied = getattr(getattr(config, 'text_config', None), 'tie_word_embeddings', None)
    if not tied:
        return set()
    names = set()
    for name in model.state_dict():
        parts = name.split('.')
        i = len(parts) - 2  # owning module of the leaf parameter/buffer
        while i >= 0:
            if parts[i] in ('base_layer', 'original_module'):
                i -= 1
            elif i >= 1 and parts[i - 1] == 'modules_to_save':
                i -= 2  # skip the adapter-name segment together with 'modules_to_save'
            else:
                break
        if i >= 0 and parts[i] == 'lm_head':
            names.add(name)
    return names


def _no_sync_context(model, should_sync):
    partition_gradients = getattr(model, 'zero_optimization_partition_gradients', None)
    if callable(partition_gradients) and partition_gradients():
        return contextlib.nullcontext()  # ZeRO-2/3 does not support no_sync.
    if not should_sync:
        if hasattr(model, 'no_sync'):
            return model.no_sync()
        from torch.distributed.fsdp import FSDPModule

        # The top-level object may wrap the FSDP-managed module; descend to the outermost FSDPModule
        # (modules() yields parents first, so the first hit is the root the setter accepts).
        fsdp_root = None
        if isinstance(model, torch.nn.Module):
            fsdp_root = model if isinstance(model, FSDPModule) else next(
                (m for m in model.modules() if isinstance(m, FSDPModule)), None)
        if fsdp_root is not None:
            return _fsdp2_no_sync_context(fsdp_root)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _fsdp2_no_sync_context(model):
    # Preserve every FSDP unit's flags across nested contexts, walking exactly what
    # set_requires_gradient_sync walks: torch 2.11's singular _fsdp_param_group or older _fsdp_param_groups.
    from torch.distributed.fsdp import FSDPModule
    previous = []
    for module in model.modules():
        if isinstance(module, FSDPModule):
            state = module._get_fsdp_state()
            groups = getattr(state, '_fsdp_param_groups', None)
            if groups is None:
                group = state._fsdp_param_group
                groups = (group, ) if group is not None else ()
            for group in groups:
                previous.append((group, group.reduce_grads, group.all_reduce_grads))
    try:
        model.set_requires_gradient_sync(False)
        yield
    finally:
        for group, reduce_grads, all_reduce_grads in previous:
            group.reduce_grads = reduce_grads
            group.all_reduce_grads = all_reduce_grads


def _get_vocab_size(config: PretrainedConfig) -> int:
    """Resolve the LM vocabulary size without running a sharded model forward."""
    vocab_size = getattr(config, 'vocab_size', None)
    if vocab_size is None:
        text_config = getattr(config, 'text_config', None)
        vocab_size = getattr(text_config, 'vocab_size', None)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError('sampling replay requires a positive vocab_size in the model config')
    return vocab_size


def _prepare_sampling_replay(
    labels: torch.Tensor,
    sampling_masks,
    temperature: float,
    vocab_size: int,
    allow_packed_masks: bool,
):
    """Build the labels and metadata shared by training and evaluation replay."""
    if labels is None:
        raise ValueError('labels are required when sampling replay is enabled')
    loss_mask = (labels != -100).bool()
    masked_labels = labels.masked_fill(~loss_mask, 0)
    metadata = prepare_replayed_selective_log_softmax(
        labels=labels,
        loss_mask=loss_mask,
        sampling_masks=sampling_masks,
        temperature=temperature,
        vocab_size=vocab_size,
        allow_packed_masks=allow_packed_masks,
    )
    return loss_mask, masked_labels, metadata


def _post_head_logits_transform(model):
    """Name of the config field that makes HF transform logits after ``lm_head``, or None."""
    config = getattr(model, 'config', None)
    for cfg in (config, getattr(config, 'text_config', None)):
        for name in ('final_logit_softcapping', 'logits_scaling', 'logit_scale'):
            value = getattr(cfg, name, None)
            if value is not None and value != 1:
                return name
    return None


def _fused_lm_head_context(model, loss_instance, labels, wants_logits):
    """``TransformersFusedCEPatch`` for a forward whose only logits consumer is a fused-linear loss.

    Keyed on the active loss declaring ``fused_lm_head``, never on a task name. A forward that
    must hand real logits to someone else (return_logits / output_fields / sampling replay) runs
    unpatched and the loss falls back to materialised logits.
    """
    if not getattr(loss_instance, 'fused_lm_head', False) or labels is None or wants_logits:
        return contextlib.nullcontext()
    transform = _post_head_logits_transform(model)
    if transform is not None:
        raise ValueError(
            f'{type(loss_instance).__name__} skips the output-head projection, but this model rescales or caps '
            f'logits after the head (config.{transform}). The transform would run on hidden states and silently '
            'corrupt the loss. Use a loss that consumes materialized logits (e.g. CrossEntropyLoss) instead.')
    from twinkle.patch import apply_context
    from twinkle.patch.transformers_fused_ce import TransformersFusedCEPatch
    return apply_context(model, TransformersFusedCEPatch())


def _derive_logps_flags(loss_instance, output_fields):
    loss_require_logits = getattr(loss_instance, 'require_logits', False) or 'logits' in output_fields
    loss_require_entropy = getattr(loss_instance, 'require_entropy', False) or 'entropies' in output_fields
    loss_require_logps = (
        getattr(loss_instance, 'require_logps', True) or bool({'logps', 'entropies'}.intersection(output_fields)))
    return loss_require_logits, loss_require_entropy, loss_require_logps


def _fused_logps_head(model):
    """Return ``(lm_head, None)`` when the head supports fused logps, else ``(None, reason)``."""
    transform = _post_head_logits_transform(model)
    if transform is not None:
        return None, f'post-head logits transform (config.{transform})'
    from twinkle.patch.transformers_emb import get_lm_head_model
    from twinkle.patch.transformers_fused_ce import _LM_HEADS
    try:
        lm_head_model = get_lm_head_model(model)
    except Exception:  # noqa: BLE001 - fall back to the materialized path
        return None, 'lm_head not found'
    head = None
    for name in _LM_HEADS:
        if hasattr(lm_head_model, name):
            head = getattr(lm_head_model, name)
            break
    if head is None:
        return None, 'lm_head not found'
    weight = getattr(head, 'weight', None)
    if weight is None:
        return None, 'lm_head has no weight'
    if hasattr(head, 'base_layer') or any('lora' in name.lower() for name, _ in head.named_parameters()):
        return None, 'LoRA-wrapped lm_head'
    if getattr(head, 'quant_state', None) is not None or getattr(weight, 'quant_state', None) is not None:
        return None, 'quantized lm_head'
    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None, f'unsupported lm_head weight dtype {weight.dtype}'
    if hasattr(weight, 'ds_id') and getattr(weight, 'requires_grad', False):
        return None, 'trainable ZeRO-3 lm_head'
    return head, None


def _use_fused_logps(enabled, model, task, loss_instance, labels, return_logits, output_fields, enable_sampling_replay,
                     loss_require_logps, loss_require_logits):
    if not enabled or labels is None or getattr(loss_instance, 'fused_lm_head', False):
        return False
    if getattr(loss_instance, 'require_values', False):
        return False
    if not get_task_spec(task).requires_logps or not loss_require_logps:
        return False
    if loss_require_logits or return_logits or enable_sampling_replay:
        return False
    if {'logits', 'values'}.intersection(output_fields):
        return False
    head, reason = _fused_logps_head(model)
    if head is None:
        logger.warning_once('fused_log_probs falls back to materialized logits for %s: %s',
                            type(model).__name__, reason)
        return False
    return True


def _fused_head_context(model, loss_instance, labels, wants_logits, fused_logps):
    if fused_logps:
        from twinkle.patch.transformers_fused_ce import TransformersFusedCEPatch
        return apply_context(model, TransformersFusedCEPatch())
    return _fused_lm_head_context(model, loss_instance, labels, wants_logits)


def _resolve_mm_graph_context(model, template):
    """Return a context manager that patches the model for multimodal uneven-graph protection.

    Only activates for a multimodal template with ``get_image_features``; ensures vision-tower
    params receive gradients even on pure-text ranks, preventing DDP/FSDP hangs.
    """
    if template is not None and getattr(template, 'is_mm', False) and hasattr(model, 'get_image_features'):
        from twinkle.patch.transformers_uneven_mm_graph import MultimodalUnevenGraphPatch
        return apply_context(model, MultimodalUnevenGraphPatch(template))
    return contextlib.nullcontext()


def _backbone_final_norm(model):
    """The backbone's final-norm module for a HF model wrapper.

    Pure-text CausalLM wrappers keep it at ``model.model.norm``; multimodal wrappers nest one
    deeper at ``model.model.language_model.norm``. Heads declaring ``final_norm_hidden`` read
    normed states, but a CausalLM forward only exposes pre-norm hidden states
    (``hidden_states[-1]``), so the wrapper applies it itself.
    """
    backbone = getattr(model, 'model', None)
    for owner in (backbone, getattr(backbone, 'language_model', None)):
        norm = getattr(owner, 'norm', None)
        if norm is not None:
            return norm
    raise ValueError(f'cannot locate the backbone final norm (model.model.norm or model.model.language_model.norm) '
                     f'on {type(model).__name__}; a head that declares final_norm_hidden needs it to reproduce its '
                     'reference readout.')


@dataclass
class OptimizerGroup(BaseOptimizerGroup):
    """Optimizer group for Transformers training."""
    adapter_config: PeftConfig = None
    loss_instance: Loss = CrossEntropyLoss
    scaler: GradScaler = None
    scaler_has_nan: bool = False
    checkpoint_engine: CheckpointEngine = None
    _handler: Any = None
    acc_strategy: str = 'token'

    def __post_init__(self):
        self._ensure_dp_group()
        self._build_metrics()

    def _build_metrics(self):
        train_metrics = [
            LossMetric(self._device_mesh, self._dp_group),
            Accuracy(self._device_mesh, self._dp_group, strategy=self.acc_strategy),
            TrainMetric(self._device_mesh, self._dp_group),
        ]
        self.train_status = TrainStatus(metrics=train_metrics)

        eval_metrics = [
            LossMetric(self._device_mesh, self._dp_group, is_training=False),
            Accuracy(self._device_mesh, self._dp_group, strategy=self.acc_strategy),
            TrainMetric(self._device_mesh, self._dp_group),
        ]
        self.eval_status = TrainStatus(metrics=eval_metrics)

    def _ensure_dp_group(self):
        if self._dp_group is not None or self._device_mesh is None:
            return
        raw_world_size = self._device_mesh._get_dp_fsdp_world_size()
        if raw_world_size <= 1:
            return
        if not dist.is_available() or not dist.is_initialized():
            return
        if dist.get_world_size() < raw_world_size:
            # World size is smaller than the requested dp/fsdp group; skip to avoid crash.
            return
        dims = [dim for dim in ('dp', 'fsdp') if self._device_mesh.has_dim(dim)]
        if not dims:
            return
        self._dp_group = self._device_mesh.create_process_group(dims)

    def _get_lr(self):
        if self.optimizer is not None:
            _lrs = []
            # DeepSpeed's engine optimizer (and accelerate's wrapper around it) exposes the
            # learning rate through get_lr(), not torch's `defaults` dict.
            _default_lr = None
            defaults = getattr(self.optimizer, 'defaults', None)
            if isinstance(defaults, dict):
                _default_lr = defaults.get('lr')
            if _default_lr is None and hasattr(self.optimizer, 'get_lr'):
                _lrs = list(self.optimizer.get_lr())
                return _lrs
            for param_group in self.optimizer.param_groups:
                _lrs.append(param_group.get('lr', _default_lr))
            return _lrs
        else:
            return []

    def accumulate_metrics(self, is_training, include_default: bool = True, metric_step: Optional[int] = None):
        self._ensure_dp_group()
        super().accumulate_metrics(is_training, include_default=include_default, metric_step=metric_step)


_default_adapter_name = ''
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_WEIGHT_DECAY = 0.01
# How many prompts go into one padded generate() during an in-model rollout. Matches the transformers
# sampler's default; larger is faster until the padding waste from mixed prompt lengths outweighs it.
_GENERATION_MAX_BATCH_SIZE = 8

#: Checkpoint files only an optimizer-state resume reads (weights-only loads skip downloading them).
_OPTIMIZER_STATE_PATTERNS = ('optimizer.pt', 'scheduler.pt', 'rng_state_rank_*.pt', 'global_step*/*', 'latest',
                             'zero_to_fp32.py', 'zero_to_torch.py')


def _read_hf_state_dict(checkpoint_dir: str) -> Dict[str, torch.Tensor]:
    """Read a full HuggingFace checkpoint directory into a CPU state dict.

    Supports both single-file and sharded ``safetensors`` layouts, falling back
    to ``pytorch_model.bin`` variants. Returns tensors on CPU.
    """
    import json

    state_dict: Dict[str, torch.Tensor] = {}
    st_index = os.path.join(checkpoint_dir, 'model.safetensors.index.json')
    st_single = os.path.join(checkpoint_dir, 'model.safetensors')
    bin_index = os.path.join(checkpoint_dir, 'pytorch_model.bin.index.json')
    bin_single = os.path.join(checkpoint_dir, 'pytorch_model.bin')

    if os.path.exists(st_index) or os.path.exists(st_single):
        from safetensors.torch import load_file
        if os.path.exists(st_index):
            with open(st_index) as f:
                weight_map = json.load(f)['weight_map']
            shards = sorted(set(weight_map.values()))
            for shard in shards:
                state_dict.update(load_file(os.path.join(checkpoint_dir, shard), device='cpu'))
        else:
            state_dict.update(load_file(st_single, device='cpu'))
    elif os.path.exists(bin_index) or os.path.exists(bin_single):
        if os.path.exists(bin_index):
            with open(bin_index) as f:
                weight_map = json.load(f)['weight_map']
            shards = sorted(set(weight_map.values()))
            for shard in shards:
                state_dict.update(
                    torch.load(os.path.join(checkpoint_dir, shard), map_location='cpu', weights_only=True))
        else:
            state_dict.update(torch.load(bin_single, map_location='cpu', weights_only=True))
    else:
        raise FileNotFoundError(f'No safetensors/bin weights found in {checkpoint_dir}')
    return state_dict


@remote_class()
class TransformersModel(TrainableModel, PreTrainedModel, CheckpointEngineMixin, DeltaTrainerMixin, FSDP2DeltaBackend):
    """The transformers model wrapper.

    Args:
        model_cls: The PreTrainedModel model class, only needed when creating a blank(not pretrained) model.
        config: The config of the model.
        model_id: The model id or path, this argument will be used in `from_pretrained`.
        device_mesh: The model device mesh to follow.
        mixed_precision: The mixed precision type.
        strategy: The training strategy to use.
        ddp_config: The DDP config to use.
        fsdp_config: The fsdp config to use.
        grad_scaler_config: The gradient scaler config to use.
        language_model_only: Opt-in for text-only training on a natively multimodal checkpoint: the
            vision tower/aligner modules named by ``model_arch`` are frozen after loading, but kept in
            the model. Full-parameter training and full checkpoints stay valid, and the default
            multimodal template keeps working. Text-only forwards skip the fake-image tower pass when
            the visual path has no trainable parameters; image inputs still run the frozen tower, and a
            vision adapter that re-enables trainable parameters keeps the dummy pass. ``model_arch``
            must name the tower prefixes; a model that carries a tower under an empty declaration
            raises instead of silently training it.
        kwargs: Any kwargs used in `from_pretrained` or `__init__`.

    If model_id is passed in, `from_pretrained` will be used, else `__init__` will be used.
    """

    @overload
    def __init__(self, *, model_cls: Type[PreTrainedModel], config: PretrainedConfig, remote_group, **kwargs) -> None:
        ...

    @overload
    def __init__(self, *, model_id: str, config: Optional[PretrainedConfig] = None, **kwargs) -> None:
        ...

    def __init__(
            self,  # noqa
            model_cls: Optional[Union[Type[PreTrainedModel], str, Type[_BaseAutoModelClass]]] = None,
            model_id: Optional[str] = None,
            config: Optional[PretrainedConfig] = None,
            device_mesh: Optional[DeviceMesh] = None,
            mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
            strategy: Literal['accelerate', 'native_fsdp', 'deepspeed'] = 'accelerate',
            ddp_config: Dict[str, Any] = None,
            fsdp_config: Dict[str, Any] = None,
            grad_scaler_config: Dict[str, Any] = None,
            memory_efficient_init: bool = False,
            deepspeed_config: Dict[str, Any] = None,
            model_loader: Optional[ModelLoaderProtocol] = None,
            gradient_checkpointing: bool = True,
            gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
            vit_gradient_checkpointing: Optional[bool] = None,
            vit_gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
            model_arch: Optional[Dict[str, Any]] = None,
            language_model_only: bool = False,
            neftune_noise_alpha: Optional[float] = None,
            acc_strategy: str = 'token',
            new_special_tokens: Optional[List[str]] = None,
            init_strategy: Optional[str] = None,
            use_liger_kernel: bool = False,
            liger_kernel_config: Optional[Dict[str, Any]] = None,
            fused_log_probs: bool = False,
            kernels: Optional[List[str]] = None,
            **kwargs):
        os.environ['TOKENIZERS_PARALLELISM'] = 'true'
        # Before the first CUDA allocation: shape-varying packed batches fragment the default
        # allocator (see enable_expandable_segments_if_requested).
        from twinkle.utils.torch_utils import enable_expandable_segments_if_requested

        enable_expandable_segments_if_requested()
        # Opt-out of the cuDNN SDPA backend (numerically equivalent fallback): sporadic
        # `mha_graph.execute` RuntimeError on Blackwell + CUDA 13. Env-gated to keep default behavior.
        if os.environ.get('TWINKLE_DISABLE_CUDNN_SDP', '0') == '1':
            torch.backends.cuda.enable_cudnn_sdp(False)
        self._try_init_process_group()
        super(PreTrainedModel, self).__init__()
        # The Default tokenizer will be used to save with a model if no template was set.
        self._default_tokenizer = None
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._fsdp_config = dict(fsdp_config or {})
        self._ddp_config = ddp_config or {}
        self._acc_strategy = acc_strategy
        self.model_arch = dict(model_arch or {})
        for _role in ('language_model', 'vision_tower', 'aligner'):
            _value = self.model_arch.get(_role)
            self.model_arch[_role] = [_value] if isinstance(_value, str) else list(_value or [])
        self.language_model_only = bool(language_model_only)
        self._memory_efficient_init = memory_efficient_init
        self._router_replay_enabled = bool(kwargs.pop('enable_router_replay', False))
        self._fused_log_probs = bool(fused_log_probs)
        self._router_replay_applied = False
        # pop: a readout-head attach request is not a from_pretrained argument. The full-tuner path has no
        # add_adapter_to_model(task=), so a seq_cls/reranker fallback threads its head here to attach before wrap.
        attach_task = kwargs.pop('task', None)
        attach_num_labels = kwargs.pop('num_labels', None)
        attach_task_head_loader = kwargs.pop('task_head_loader', None)
        self._decide_strategy(strategy, deepspeed_config=deepspeed_config, model_loader=model_loader)
        self.grad_scaler_config = grad_scaler_config
        if model_id is not None:
            model_id = HubOperation.download_model(model_id, revision=kwargs.get('revision'))
        self.model_id = model_id
        self._model_loader = model_loader
        # pop: tokenizer_id is not a from_pretrained argument, so it must not leak into the model
        # construction kwargs below.
        self.tokenizer_id = kwargs.pop('tokenizer_id', self.model_id)
        if config is not None:
            self.hf_config = config
        elif model_loader is not None and model_id is not None:
            # A caller-supplied loader (ModelLoaderProtocol) owns construction; it reads the config
            # off the downloaded dir and may rewrite it (process_config).
            self.hf_config = model_loader.process_config(model_loader.build_config(model_id))
        else:
            from transformers import AutoConfig

            # Fallback path (no ModelLoader): this config load may execute the checkpoint's own
            # Python. State it loudly -- the same advisory class as a hardcoded trust_remote_code.
            logger.warning_once(
                'loading %s with trust_remote_code=True: the checkpoint\'s own Python code '
                'will execute inside this process. Only use checkpoints you trust.', model_id)
            self.hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        if model_loader is None or model_id is None:
            if model_cls is None and getattr(self.hf_config, 'architectures', None):
                model_cls = self.hf_config.architectures[0]
            if model_cls is None:
                model_cls = AutoModelForCausalLM
            if isinstance(model_cls, str):
                model_cls = getattr(transformers, model_cls)
        if model_loader is not None and model_id is not None:
            # Full takeover: the loader builds the processor, the pretrained model and post-processes
            # it; native FSDP's other ranks construct on meta and receive shards during wrap_model().
            processor = model_loader.process_tokenizer(model_loader.build_processor(model_id, self.hf_config))
            self._default_tokenizer = processor
            if self._should_init_empty_pretrained_model_on_this_rank():
                model = self._init_empty_model_from_config(
                    model_cls, model_loader=model_loader, processor=processor, **kwargs)
            else:
                load_kwargs = {**kwargs, **self.strategy.init_kwargs()}
                with self.strategy.pretrained_load_context():
                    model = model_loader.build_model(
                        model_id, config=self.hf_config, processor=processor, **load_kwargs)
            self.model = model_loader.process_model(model)
        elif model_id is None:
            self.model = model_cls.from_config(self.hf_config, **kwargs)
        elif self._should_init_empty_pretrained_model_on_this_rank():
            self.model = self._init_empty_model_from_config(model_cls, **kwargs)
        else:
            load_kwargs = {**kwargs, **self.strategy.init_kwargs()}
            with self.strategy.pretrained_load_context():
                self.model = model_cls.from_pretrained(model_id, config=self.hf_config, **load_kwargs)
        if self.language_model_only:
            from .frozen_tower import mark_language_model_only
            mark_language_model_only(self.model, self.model_arch)
            self._apply_parameter_freezes(freeze_towers={'vision_tower': True, 'aligner': True})
        # from_pretrained/from_config may deepcopy the config before applying runtime overrides;
        # keep Twinkle's config reference aligned with the config the model actually uses.
        self.hf_config = self.model.config
        logger.info_once(f'[TransformersModel] attn_implementation: requested={kwargs.get("attn_implementation")!r}, '
                         f'resolved={getattr(self.model.config, "_attn_implementation", None)!r}')
        # Gated worker-side so the flag is honored under Ray too, where a driver-side post-construction
        # reach into ``model.model`` only touches the proxy stub and silently no-ops.
        if gradient_checkpointing:
            gc_kwargs = gradient_checkpointing_kwargs
            if not gc_kwargs or 'use_reentrant' not in gc_kwargs:
                # Match v4's trainer default: plain DDP needs non-reentrant checkpointing (reentrant + DDP marks
                # a variable ready twice); FSDP, deepspeed and single-process runs keep the transformers default.
                strategy = self.strategy
                if (type(strategy).__name__ == 'AccelerateStrategy' and strategy._get_fsdp_plugin() is None
                        and getattr(strategy.accelerator, 'num_processes', 1) > 1):
                    gc_kwargs = {**(gc_kwargs or {}), 'use_reentrant': False}
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        self._vit_gradient_checkpointing_config = (vit_gradient_checkpointing, vit_gradient_checkpointing_kwargs)
        vision_tower_names = self.model_arch.get('vision_tower')
        if vit_gradient_checkpointing is not None and vision_tower_names:
            self._configure_vit_gradient_checkpointing(vit_gradient_checkpointing, vit_gradient_checkpointing_kwargs,
                                                       vision_tower_names)

        if neftune_noise_alpha:
            self._activate_neftune(neftune_noise_alpha)
        # Post-load module surgery is gated worker-side (under Ray the driver holds a proxy stub);
        # all of it runs before the optimizer group is built so it sees the final parameters.
        if use_liger_kernel:
            self._apply_liger_kernel(liger_kernel_config)
        if kernels:
            from twinkle.kernel import kernelize, select_kernel_ops
            kernelize(self.model, select_kernel_ops(kernels))
        if new_special_tokens:
            self._apply_new_special_tokens(new_special_tokens)
        self._ensure_input_embedding_vocab()
        if init_strategy is not None:
            self._apply_init_strategy(init_strategy)
        self.sp_strategy = None
        self._model_wrapped = False
        self._model_prepared = False
        if attach_task is not None or attach_task_head_loader is not None:
            # Attach before the optimizer group / strategy wrap discover parameters, so the head
            # rides gradient sync exactly like the adapter path's add_adapter_to_model(task=).
            self._add_task_head(_default_adapter_name, attach_task or 'decision', attach_task_head_loader,
                                attach_num_labels)
            get_task_spec_obj(attach_task or 'decision').reactivate(self.model)
        self.optimizer_group: Dict[str, OptimizerGroup] = {
            _default_adapter_name: self._construct_default_optimizer_group()
        }
        self.optimizer_group[_default_adapter_name].adapter_name = _default_adapter_name
        self.active_group = _default_adapter_name

    # Optional training features (NEFTune noise, Liger kernels) applied to the constructed model;
    # same-named methods stay so subclasses can override them.

    def _activate_neftune(self, neftune_noise_alpha: float) -> None:
        """Add NEFTune uniform noise to the embedding output during training only.

        Scale is ``alpha / sqrt(seq_len * hidden)``; a no-op in eval mode. Registered on the
        input-embedding module object, which a later LoRA/DDP wrap preserves.
        """
        embeddings = self.model.get_input_embeddings()
        if embeddings is None:
            logger.warning('neftune_noise_alpha is set but the model exposes no input embeddings; '
                           'skipping NEFTune.')
            return

        def neftune_post_forward_hook(module, input, output):
            if not module.training:
                return output
            dims = torch.tensor(output.size(1) * output.size(2))
            mag_norm = neftune_noise_alpha / torch.sqrt(dims)
            return output + torch.zeros_like(output).uniform_(-mag_norm, mag_norm)

        embeddings.register_forward_hook(neftune_post_forward_hook)

    def _apply_liger_kernel(self, liger_kernel_config: Optional[Dict[str, Any]] = None) -> None:
        """Patch the HF module's per-layer ops with Liger kernels via the mapping-driven ``kernelize``.

        ``liger_kernel_config`` (an ``{op: bool}`` dict) switches individual ops off; None keeps the
        default. ``kernelize`` mutates in place, so it runs at the end of construction, before the
        optimizer is built.
        """
        from twinkle.kernel import kernelize
        kernelize(self.model, self._liger_kernel_mapping(liger_kernel_config))

    @staticmethod
    def _liger_kernel_mapping(liger_kernel_config: Optional[Dict[str, Any]]) -> Optional[dict]:
        """DEFAULT_KERNEL_CONFIG minus any op the config switches off; None keeps the built-in default.

        Returning None (not a copy) keeps ``kernelize``'s DEBUG-level family-skips instead of
        WARNING. 'fused_linear_cross_entropy' is not a kernelize op; the recipe maps it to the
        fused-linear loss's ``fused_lm_head`` flag.
        """
        if not liger_kernel_config:
            return None
        from twinkle.kernel.config import DEFAULT_KERNEL_CONFIG
        disabled = {op for op, enabled in liger_kernel_config.items() if not enabled}
        return {
            target: choice
            for target, choice in DEFAULT_KERNEL_CONFIG.items() if getattr(choice, 'op', None) not in disabled
        }

    def _apply_new_special_tokens(self, new_special_tokens: List[str]) -> None:
        """Grow the tokenizer's vocabulary with ``new_special_tokens`` and resize the embeddings to match.

        ``new_special_tokens`` is an already-resolved token list (file expansion happens driver-side).
        The embedding is resized to a multiple of 128, only when tokens were actually added. With no
        processor loaded, a tokenizer is built from ``tokenizer_id`` so ``save`` writes a matching vocab.
        """
        processor = self._default_tokenizer
        if processor is None:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained(self.tokenizer_id, trust_remote_code=True)
            self._default_tokenizer = processor
        tokenizer = unwrap_tokenizer(processor)
        added = tokenizer.add_special_tokens({'additional_special_tokens': list(new_special_tokens)})
        if added:
            vocab_size = ((len(tokenizer) + 127) // 128) * 128
            # Grow only, never shrink: a base embedding can be wider than the aligned tokenizer length
            # (Qwen3 ships 151936 rows for 151669 tokens) and the sampler engine expects every row.
            # Under ZeRO-3 the weight is a placeholder, so its real row count comes from ``ds_shape``.
            weight = getattr(self.model.get_input_embeddings(), 'weight', None)
            if weight is not None:
                vocab_size = max(vocab_size, _full_param_shape(weight)[0])
            self.model.resize_token_embeddings(vocab_size)

    def _ensure_input_embedding_vocab(self) -> None:
        """Widen a remote-code checkpoint's embedding to the tokenizer vocab, input plus vocab head.

        Some remote-code reward checkpoints ship an input embedding narrower than the tokenizer;
        the generic ``resize_token_embeddings`` would also widen the tied output head (a reward
        model's ``v_head``), corrupting it. So the head is widened only when it is a vocabulary
        projection, identified by its row count matching the input embedding's.

        Meta builds resize too: only the loading rank holds real weights, so skipping meta would
        leave the ranks with different vocab widths for the rank0-sourced shard broadcast.
        """
        emb = self.model.get_input_embeddings()
        if emb is None:
            return
        processor = self._default_tokenizer
        if processor is None:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained(self.tokenizer_id, trust_remote_code=True)
        tokenizer = unwrap_tokenizer(processor)
        ensure_input_embedding_vocab(self.model, tokenizer)

    def _apply_init_strategy(self, init_strategy: str) -> None:
        """Re-initialize the weights a blank / partially-loaded config left uninitialized.

        Only parameters whose scale is non-finite or absurdly large (> 1e7) are touched; a properly
        loaded checkpoint is left intact. Runs on the real module (worker-side under Ray).
        """
        from torch import nn

        def high_dim(param, init):
            if param.dim() > 1:
                init(param)
            elif param.dim() == 1 and param.numel() > 0:
                nn.init.zeros_(param)

        initializers = {
            'zero':
            nn.init.zeros_,
            'uniform':
            lambda param: nn.init.uniform_(param, -0.1, 0.1),
            'normal':
            lambda param: nn.init.normal_(param, 0.0, 0.01),
            'xavier_uniform':
            lambda param: high_dim(param, nn.init.xavier_uniform_),
            'xavier_normal':
            lambda param: high_dim(param, nn.init.xavier_normal_),
            'kaiming_uniform':
            lambda param: high_dim(
                param, lambda value: nn.init.kaiming_uniform_(value, mode='fan_out', nonlinearity='leaky_relu', a=0.1)),
            'kaiming_normal':
            lambda param: high_dim(param, lambda value: nn.init.kaiming_normal_(
                value, mode='fan_in', nonlinearity='relu')),
            'orthogonal':
            lambda param: high_dim(param, nn.init.orthogonal_),
        }
        if init_strategy not in initializers:
            raise ValueError(f'Unknown init_strategy={init_strategy!r}; expected one of {sorted(initializers)}.')
        initialize = initializers[init_strategy]
        with torch.no_grad():
            for param in self.model.parameters():
                if param.numel() == 0:
                    continue
                mean_abs = param.abs().mean()
                std = param.std()
                if not torch.isfinite(mean_abs) or not torch.isfinite(std) or mean_abs > 1e7 or std > 1e7:
                    initialize(param)

    def _refresh_vit_gradient_checkpointing(self):
        """Re-evaluate ViT checkpointing after adapters may have changed tower trainability."""
        enabled, gradient_checkpointing_kwargs = getattr(self, '_vit_gradient_checkpointing_config', (None, None))
        tower_names = self.model_arch.get('vision_tower') or []
        if enabled is not None and tower_names:
            self._configure_vit_gradient_checkpointing(enabled, gradient_checkpointing_kwargs, tower_names)

    def _configure_vit_gradient_checkpointing(self, enabled, gradient_checkpointing_kwargs, tower_names):
        """Enable/disable ViT checkpointing, skipping a frozen tower.

        HF's ``gradient_checkpointing_enable`` warns that a vision tower exposes no input
        embeddings. A frozen tower needs no checkpointing and would only emit that warning,
        so leave it disabled.
        """
        from twinkle.utils import deep_getattr

        for tower_name in tower_names:
            tower = deep_getattr(self.model, tower_name)
            if tower is None:
                continue
            if enabled and isinstance(tower, torch.nn.Module) and not any(parameter.requires_grad
                                                                          for parameter in tower.parameters()):
                set_vision_tower_checkpointing(tower, tower_name, False, gradient_checkpointing_kwargs)
                logger.info_once(f'vision-tower gradient checkpointing skipped for {tower_name}: the tower is frozen')
                continue
            set_vision_tower_checkpointing(tower, tower_name, enabled, gradient_checkpointing_kwargs)

    def _should_init_empty_pretrained_model_on_this_rank(self) -> bool:
        use_rank0_broadcast = getattr(self.strategy, 'use_rank0_pretrained_broadcast', lambda: False)
        if not (use_rank0_broadcast() and dist.is_available() and dist.is_initialized()):
            return False
        return not self.strategy.is_pretrained_loading_source()

    def _init_empty_model_from_config(self, model_cls, *, model_loader=None, processor=None, **kwargs):
        from accelerate import init_empty_weights

        logger.info('Initializing model on meta; native FSDP will load parameter shards from the node-local source.')
        config_kwargs = filter_from_config_kwargs(kwargs)
        with init_empty_weights(include_buffers=False):
            if model_loader is not None:
                build_from_config = getattr(model_loader, 'build_model_from_config', None)
                if not callable(build_from_config):
                    raise ValueError(f'{type(model_loader).__name__} must implement build_model_from_config() '
                                     'to use memory_efficient_init with native FSDP.')
                model = build_from_config(self.hf_config, processor=processor, **config_kwargs)
            elif hasattr(model_cls, 'from_config'):
                model = model_cls.from_config(self.hf_config, **config_kwargs)
            else:
                model = model_cls._from_config(self.hf_config, **config_kwargs)
        if hasattr(model, 'tie_weights'):
            model.tie_weights()
        return model

    def _decide_strategy(self,
                         strategy: Literal['accelerate', 'native_fsdp', 'deepspeed'],
                         deepspeed_config: Dict[str, Any] = None,
                         model_loader=None):
        if self.device_mesh is not None and self.device_mesh.pp_world_size > 1:
            raise ValueError(
                f'The transformers backend has no pipeline-parallel runtime (pp_world_size='
                f'{self.device_mesh.pp_world_size}): its strategies wire dp/fsdp/tp/cp/sp only, and transformers '
                '5.x ships pp_plan as a declaration layer with no training scheduler. Run pp>1 with '
                '--backend megatron.')
        self._expert_parallel_config = self._fsdp_config.pop('expert_parallel', None)
        self._enable_expert_parallel = self._should_enable_expert_parallel(self._expert_parallel_config,
                                                                           self.device_mesh)
        self._expert_parallel_applied = False

        if strategy == 'deepspeed':
            # A loader that pins host tables while loading must see unflattened parameters, so
            # partitioning has to wait until prepare_model_for_training has run (see wrap_model).
            defer_zero3 = bool(getattr(model_loader, 'needs_full_params_during_load', False))
            self.strategy = DeepSpeedStrategy(
                mixed_precision=self.mixed_precision,
                deepspeed_config=deepspeed_config,
                device_mesh=self.device_mesh,
                zero3_init=not defer_zero3,
            )
        else:
            use_native_fsdp = self._enable_expert_parallel or strategy == 'native_fsdp'
            if use_native_fsdp:
                ep_size = (self._expert_parallel_config.get('ep_size') if self._expert_parallel_config else None)
                if ep_size is None and self.device_mesh is not None:
                    ep_size = getattr(self.device_mesh, 'ep_size', None)
                self.strategy = NativeFSDPStrategy(
                    mixed_precision=self.mixed_precision,
                    fsdp_config=self._fsdp_config,
                    device_mesh=self.device_mesh,
                    memory_efficient_init=self._memory_efficient_init,
                    enable_ep=self._enable_expert_parallel,
                    ep_size=ep_size,
                )
            else:
                self.strategy = AccelerateStrategy(
                    mixed_precision=self.mixed_precision,
                    ddp_config=self._ddp_config,
                    fsdp_config=self._fsdp_config,
                    device_mesh=self.device_mesh,
                    memory_efficient_init=self._memory_efficient_init)

        # Sequence parallel ("ulysses") is derived from dp/fsdp ranks; it does not change world size.
        # We construct `sp_strategy` after the underlying HF model is initialized (see __init__).
        self._enable_sp = False
        if self.device_mesh is not None:
            sp_size = getattr(self.device_mesh, 'ulysses_size', None)
            self._enable_sp = bool(sp_size and sp_size > 1)

    def _ensure_sp_strategy(self) -> None:
        if not getattr(self, '_enable_sp', False):
            return
        if self.sp_strategy is not None:
            return
        from .strategy.sequence_parallel import SequenceParallelStrategy

        self.sp_strategy = SequenceParallelStrategy(
            self.device_mesh,
            {},
            model=self.model,
            tokenizer_id=self.tokenizer_id,
        )

    def _ensure_gdn_padding_free_patch(self) -> None:
        """Install the non-SP GatedDeltaNet patch before wrapping the model."""
        self._gdn_padding_free_enabled = False
        if getattr(self, '_enable_sp', False):
            return
        if not getattr(self.model, '_twinkle_gdn_padding_free_patched', False):
            from twinkle.patch.gdn_padding_free import GatedDeltaNetPaddingFreePatch

            apply_patch(self.model, GatedDeltaNetPaddingFreePatch, hf_config=self.hf_config, enable_sp=False)
        self._gdn_padding_free_enabled = bool(getattr(self.model, '_twinkle_gdn_padding_free_patched', False))

    def _get_default_group(self):
        """Get the only group, else return the default one"""
        if len(self.optimizer_group) == 1:
            return next(iter(self.optimizer_group))
        return self.active_group

    def __repr__(self) -> str:
        # nn.Module.__repr__ dumps the full tree; RayTaskError interpolates actor repr
        # into the exception string and that dump swallows the real traceback.
        return f'{type(self).__name__}(model_id={getattr(self, "model_id", None)!r})'

    def _fill_deepspeed_auto(self, kwargs: Dict[str, Any]) -> None:
        """Give a DeepSpeed strategy the call's batch geometry before the first wrap.

        The strategy needs micro_batch_size and gradient_accumulation_steps to resolve its
        config's "auto" placeholders before zero.Init / prepare run.
        """
        fill = getattr(self.strategy, 'fill_auto', None)
        if fill is None:
            return
        micro_batch_size = kwargs.get('micro_batch_size')
        if micro_batch_size is None:
            inputs = kwargs.get('inputs')
            micro_batch_size = len(inputs) if isinstance(inputs, (list, tuple)) else 1
        ga = None
        for group in self.optimizer_group.values():
            ga = getattr(group, 'gradient_accumulation_steps', None)
            if ga:
                break
        fill(int(micro_batch_size), int(ga or 1))

    def _prepare_model_for_training(self):
        """Run the loader's ``prepare_model_for_training`` once, before any state_dict is read.

        Tuning has established requires_grad by now; the loader pins what it keeps on host (e.g. a
        frozen PLE n-gram table) and settles placement. Wrapping is deliberately not part of this:
        the strategies wrap lazily at the first forward, and a wrap moved ahead of that (e.g. by a
        weight export) would skip what the forward path resolves first, such as DeepSpeed's
        ``"auto"`` fields.
        """
        if self._model_prepared:
            return
        prepare = getattr(getattr(self, '_model_loader', None), 'prepare_model_for_training', None)
        if prepare is not None:
            prepare(self.strategy.unwrap_model(self.model), self.strategy)
        self._model_prepared = True

    def _settle_hub_kernels(self) -> None:
        """Complete hub kernelization once, before the first scoring forward.

        transformers kernelizes on a train-mode flip and does not uninstall on the way back, so a
        model loaded in inference mode scores the first old-logp batch on the torch reference while
        the training pass already runs the fused kernel (measured max|delta logp| 1.822 on Qwen3.5).
        One flip here, restoring the previous mode, puts both lanes on the kernel path.
        """
        model = self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model
        if not getattr(model, 'use_kernels', False):
            return
        was_training = model.training
        model.train(True)
        model.train(was_training)

    def _lazy_wrap_model(self):
        if not self._model_wrapped:
            # Tuning has established requires_grad; placement must finish before EP/FSDP captures state.
            self._prepare_model_for_training()
            self._settle_hub_kernels()
            optimizer_groups = [og for og in self.optimizer_group.values() if og.optimizer is not None]
            self.strategy.capture_pre_ep_state_if_needed(self.model, enable_ep=self._enable_expert_parallel)
            self._maybe_apply_expert_parallel()
            self._ensure_sp_strategy()
            if self.sp_strategy is not None:
                self.sp_strategy.initialize()
            self._ensure_gdn_padding_free_patch()
            if self.model_arch['aligner']:
                from .vision_keepalive import VisionKeepAlive

                base_model = self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model
                # Text-only checkpoints can declare a multimodal model_arch yet have no visual tower;
                # only keep alive aligners that actually exist so the wrap does not raise.
                aligners = []
                for path in self.model_arch['aligner']:
                    try:
                        base_model.get_submodule(path)
                    except AttributeError:
                        continue
                    aligners.append(path)
                if aligners:
                    self._vision_keepalive = VisionKeepAlive(base_model, self.model, aligners)

            if optimizer_groups:
                result = self.strategy.wrap_model(self.model, *(group.optimizer for group in optimizer_groups))
                self.model = result[0]
                for optimizer_group, optimizer in zip(optimizer_groups, result[1:], strict=True):
                    optimizer_group.optimizer = optimizer
                    self._rebind_lr_scheduler(optimizer_group, optimizer)
                    self.register_mm_forward_hook(optimizer_group)
            else:
                # maybe forward_only, no optimizer_group available
                result = self.strategy.wrap_model(self.model)
                if isinstance(result, tuple):
                    self.model = result[0]
                else:
                    self.model = result
            self._model_wrapped = True

    @staticmethod
    def _rebind_lr_scheduler(optimizer_group: OptimizerGroup, optimizer: Optimizer) -> None:
        """Put a group's LR scheduler onto the optimizer the wrap actually installed.

        A strategy may hand back an optimizer whose param groups differ (DeepSpeed drops empty
        groups): REBUILD the scheduler from its construction spec when the group count changed
        (a LambdaLR keeps one lambda per original group), merely re-bind when unchanged. A wrap
        returning the same optimizer object is a no-op; the rebuild happens before any step.
        """
        scheduler = getattr(optimizer_group, 'lr_scheduler', None)
        if scheduler is None or scheduler.optimizer is optimizer:
            return
        spec = getattr(optimizer_group, '_scheduler_spec', None)
        if spec is not None and len(optimizer.param_groups) != len(scheduler.base_lrs):
            scheduler_cls, spec_kwargs = spec
            rebuilt = construct_class(
                scheduler_cls,
                LRScheduler, [torch.optim.lr_scheduler, twinkle.module.scheduler],
                optimizer=optimizer,
                **spec_kwargs)
            optimizer_group.lr_scheduler = rebuilt
            logger.info(
                'rebuilt the lr scheduler on the wrapped optimizer: %s param group(s) survived '
                'the wrap (the scheduler was built on %s).', len(optimizer.param_groups), len(scheduler.base_lrs))
            return
        scheduler.optimizer = optimizer
        # A group lacking ``initial_lr`` must NOT fall back to its CURRENT lr (on resume that is the
        # already-decayed value, decaying twice); the scheduler's own base_lrs is authoritative.
        prior_base_lrs = scheduler.base_lrs
        scheduler.base_lrs = [
            group['initial_lr'] if 'initial_lr' in group else prior_base
            for group, prior_base in zip(optimizer.param_groups, prior_base_lrs)
        ]

    def register_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        model = self.strategy.unwrap_model(self.model)
        template = optimizer_group.template
        assert template is not None

        def forward_hook(model, args, kwargs):
            selected_group = getattr(self, '_forward_optimizer_group', None)
            if selected_group is None:
                selected_group = self.optimizer_group.get(self._get_default_group())
            if selected_group is optimizer_group:
                return template.pre_forward_hook(model, args, kwargs)

        optimizer_group._handler = model.register_forward_pre_hook(forward_hook, with_kwargs=True)

    @contextlib.contextmanager
    def _mm_forward_context(self, optimizer_group: OptimizerGroup):
        previous = getattr(self, '_forward_optimizer_group', None)
        self._forward_optimizer_group = optimizer_group
        try:
            yield
        finally:
            self._forward_optimizer_group = previous

    def unregister_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        if optimizer_group._handler is not None:
            optimizer_group._handler.remove()
            optimizer_group._handler = None

    @staticmethod
    def _should_enable_expert_parallel(expert_parallel_config: Optional[Dict[str, Any]],
                                       device_mesh: Optional[DeviceMesh]) -> bool:
        if expert_parallel_config is None or device_mesh is None:
            return False
        # Check ep_size from config first, then from device_mesh.ep_size attribute
        ep_size = expert_parallel_config.get('ep_size') or getattr(device_mesh, 'ep_size', None) or 1
        if ep_size <= 1:
            return False
        return expert_parallel_config.get('enabled', True)

    def _maybe_apply_expert_parallel(self):
        if not self._enable_expert_parallel or self._expert_parallel_applied:
            return
        self._ensure_optimizer_dp_groups()
        model = self.strategy.unwrap_model(self.model)
        ep_fsdp_mesh = getattr(self.strategy, 'ep_fsdp_device_mesh', None)
        apply_expert_parallel(
            model,
            self.device_mesh,
            config=self._expert_parallel_config,
            ep_fsdp_device_mesh=ep_fsdp_mesh,
        )
        self._expert_parallel_applied = True

    def _maybe_apply_router_replay(self):
        """Lazily register MoE blocks and (for EP=1) wrap their forwards."""
        if not self._router_replay_enabled or self._router_replay_applied:
            return
        model = self.strategy.unwrap_model(self.model)
        from .moe.router_replay import RouterReplay
        RouterReplay.apply_router_replay_patch(model)
        self._router_replay_applied = True

    def _router_replay(self, action, *, routed_experts=None, batch_size=1, manual_cleanup=False, replay_mask=None):
        """Set up routing replay before a model forward; returns the per-call :class:`RouterReplay`.

        A disabled/absent action yields the null object (all methods no-op); call ``finish()``
        after the forward to gather recorded indices (RECORD) and clear global state.
        """
        from .moe.router_replay import RouterReplay
        if action is None:
            return RouterReplay(action=None)
        if not getattr(self, '_router_replay_enabled', False):
            raise ValueError('Routing replay was requested, but the model was built with enable_router_replay=False. '
                             'Set enable_router_replay=True when constructing the model '
                             '(in the model application args for a remote deployment).')
        self._maybe_apply_router_replay()
        return RouterReplay(
            action=action,
            routed_experts=routed_experts,
            batch_size=batch_size,
            manual_cleanup=manual_cleanup,
            replay_mask=replay_mask,
            model=lambda: self.strategy.unwrap_model(self.model),
            apply_patch=None,  # already applied by _maybe_apply_router_replay above
        )

    def _ensure_optimizer_dp_groups(self):
        for optimizer_group in self.optimizer_group.values():
            if not isinstance(optimizer_group, OptimizerGroup):
                continue
            before = optimizer_group._dp_group
            optimizer_group._ensure_dp_group()
            if before is None and optimizer_group._dp_group is not None:
                optimizer_group._build_metrics()

    def _construct_default_optimizer_group(self):
        # Reuse the processor the family loader resolved: a checkpoint may keep its tokenizer in a
        # subfolder (laya) or ship only a stub root config, so re-reading tokenizer_id can fail.
        processor = self._default_tokenizer
        if processor is not None and getattr(processor, 'config', None) is None:
            processor.config = self.hf_config
        return OptimizerGroup(
            loss_instance=CrossEntropyLoss(reduction='sum'),
            template=Template(self.tokenizer_id, processor=processor),
            processor=InputProcessor(self.device_mesh),
            _device_mesh=self.device_mesh,
            acc_strategy=self._acc_strategy,
        )

    def _restore_loss_inputs(self, inputs, labels, loss_scale=None, channel=None, completion_mask=None):
        """Put the loss-related tensors popped before the model call back onto ``inputs``."""
        inputs['labels'] = labels
        if loss_scale is not None:
            inputs['loss_scale'] = loss_scale
        if channel is not None:
            inputs['channel'] = channel
        if completion_mask is not None:
            inputs['completion_mask'] = completion_mask

    def _postprocess_forward_outputs(self,
                                     outputs,
                                     *,
                                     labels,
                                     task,
                                     temperature,
                                     sampling_masks,
                                     return_logits,
                                     loss_instance,
                                     replay=None,
                                     output_fields=frozenset(),
                                     fused_logps=False):
        """Shared forward/forward_only tail: derive logps/entropy/values, then reclaim logits memory.

        ``replay`` is the ``(loss_mask, masked_labels, metadata)`` tuple from ``_prepare_sampling_replay``
        when sampling replay is enabled. ``output_fields`` is the caller's explicit channel
        request: it widens the derivation gates beyond the loss's own require_* flags.
        """
        # HF ModelOutput can expose read-only properties that its item assignment sets as attributes.
        outputs = dict(outputs)
        loss_require_logits, loss_require_entropy, loss_require_logps = _derive_logps_flags(
            loss_instance, output_fields)
        loss_require_values = getattr(loss_instance, 'require_values', False) or 'values' in output_fields
        if get_task_spec(task).requires_logps and labels is not None and loss_require_logps:
            if fused_logps:
                if loss_require_values:
                    raise RuntimeError('fused_logps cannot produce the values channel required by this loss')
                head = outputs.pop('lm_head', None)
                if head is None:
                    raise RuntimeError('fused_logps requested but the lm_head patch was not installed')
                from twinkle.model.fused_log_probs import fused_log_probs_from_head
                result = fused_log_probs_from_head(
                    outputs['logits'], labels, head, temperature=temperature, return_entropy=loss_require_entropy)
                if loss_require_entropy:
                    outputs['logps'], outputs['entropies'] = result
                else:
                    outputs['logps'] = result
                outputs['logits'] = None
            elif replay is not None:
                loss_mask, masked_labels, replay_metadata = replay
                outputs['logps'] = replayed_selective_log_softmax(
                    logits=outputs['logits'],
                    labels=masked_labels,
                    loss_mask=loss_mask,
                    sampling_masks=sampling_masks,
                    temperature=temperature,
                    metadata=replay_metadata,
                )
            else:
                loss_mask = (labels != -100).bool()
                masked_labels = labels.masked_fill(~loss_mask, 0)
                logits = outputs['logits']
                if temperature != 1.0:
                    # Divide in place unless the raw logits outlive this block (a caller or the loss
                    # reads them, or values are derived from them): a copy holds a second [B, T, V].
                    if return_logits or loss_require_logits or loss_require_values:
                        logits = logits / temperature
                    else:
                        logits.div_(temperature)
                if loss_require_entropy:
                    outputs['logps'], outputs['entropies'] = selective_log_softmax(
                        logits, masked_labels, return_entropy=True, vocab_parallel=False)
                else:
                    # HF logits are always FULL vocab (DTensor TP replicates); never let a co-resident
                    # Megatron TP>1 student's global mpu state route them into vocab-parallel CE.
                    outputs['logps'] = selective_log_softmax(logits, masked_labels, vocab_parallel=False)
                del logits
        if loss_require_values:
            values = outputs['logits']
            outputs['values'] = values.squeeze(-1) if values.dim() == 3 and values.shape[-1] == 1 else values
        outputs['past_key_values'] = None
        # Raw encoder-tower features are token-axis intermediates, not per-sample channels: the
        # sample-order merger cannot carry them; reclaim unconditionally so output key sets agree.
        outputs['image_hidden_states'] = None
        outputs['image_outputs'] = None
        outputs['audio_hidden_states'] = None
        if not (return_logits or loss_require_logits):
            outputs['logits'] = None
        return outputs

    def _finalize_forward_outputs(self,
                                  inputs,
                                  outputs,
                                  *,
                                  processor,
                                  task,
                                  optimizer_config,
                                  is_training,
                                  forward_kwargs,
                                  loss_instance,
                                  return_logits,
                                  recorded_routing,
                                  output_frame='sequence',
                                  output_fields=None,
                                  response_rows=None,
                                  keep_logits_on_device: bool = False):
        """Shared forward/forward_only tail: SP postprocess, unpack, status recording, and the return copy.

        ``output_frame='response'`` projects THE RETURN COPY ONLY onto per-sample response rows
        (see :meth:`TrainableModel.project_response_frame`); the internal training chain reads the
        untouched full-length tensors recorded in ``status.outputs``.
        """
        inputs, outputs = processor.postprocess_outputs(
            inputs,
            outputs,
            task=task,
            gather_fn=self.sp_strategy.gather_loss_tensors if self.sp_strategy is not None else None,
            reduce_fn=self.sp_strategy.all_reduce if self.sp_strategy is not None else None)
        status = optimizer_config.train_status if is_training else optimizer_config.eval_status
        optimizer_config.last_forward_training = is_training
        status.inputs = inputs
        status.outputs = outputs
        status.forward_kwargs = forward_kwargs
        if is_training:
            status.loss_reduction = getattr(loss_instance, 'reduction', 'mean')
        status.loss_value = outputs.get('aux_loss', 0)
        return_outputs = copy(outputs)
        # The head is an internal loss input, not a model output or RPC payload.
        if 'lm_head' in return_outputs:
            del return_outputs['lm_head']
        if not return_logits and 'logits' not in (output_fields or ()):
            return_outputs['logits'] = None
        if recorded_routing is not None:
            return_outputs['routed_experts'] = recorded_routing
        if output_frame == 'response':
            return_outputs = self.project_response_frame(
                return_outputs,
                labels=inputs.get('labels'),
                completion_mask=inputs.get('completion_mask'),
                rows=response_rows,
                tokenizer=optimizer_config.template,
                keep_logits_on_device=keep_logits_on_device)
        if output_fields:
            for name in output_fields:
                if return_outputs.get(name) is None:
                    raise ValueError(f'output_fields requested {name!r} but this forward produced none')
        return return_outputs

    def _strip_encoder_position_ids(self, model, inputs):
        """Drop twinkle's synthetic ``position_ids`` for encoder backbones that derive their own.

        BERT/RoBERTa/XLM-R embeddings gather the token-type buffer using ``position_ids`` as the
        index; twinkle's -1 padding sentinel is out of bounds for that gather (CUDA assert). Hand
        the model a copy without the synthetic position_ids (HF derives them from input_ids); the
        caller's original dict keeps them for pooling. Causal LMs never take this branch.
        """
        if 'position_ids' not in inputs or 'input_ids' not in inputs:
            return inputs
        derives = getattr(model, '_twinkle_derives_position_ids', None)
        if derives is None:
            derives = any(hasattr(m, 'create_position_ids_from_input_ids') for m in model.modules())
            model._twinkle_derives_position_ids = derives
        if not derives:
            return inputs
        return {k: v for k, v in inputs.items() if k != 'position_ids'}

    def _clamp_padded_position_ids(self, inputs):
        """Keep twinkle's -1 padding sentinel out of a causal LM's arithmetic on ``position_ids``.

        Rotary ignores the padded slots, but models computing on raw positions before attention
        do not (e.g. llama-4 scaling takes log(0) at pos=-1, giving NaN backward). Padded slots are
        masked out of the loss, so clamp them to 0 on the copy handed to the model; the caller's
        dict stays intact for pooling.

        Packed / padding-free batches are left alone: their -1 tail pad sits inside the last
        ``cu_seqlens`` segment and turning it into 0 would invent a segment boundary.

        No ``bool(tensor)`` before the shape checks: that is a device sync on every micro-batch.
        """
        pos = inputs.get('position_ids')
        if not torch.is_tensor(pos):
            return inputs
        if any(k in inputs for k in ('cu_seq_lens_q', 'cu_seqlens_q', 'packed_seq_params')):
            return inputs
        ref = pos[0] if pos.dim() == 3 else pos
        if ref.dim() == 2 and ref.shape[0] > 1:
            # One sequence per row: packed / padding-free batches arrive as a single concatenated
            # row, so a multi-row batch is never packed. Clamp without reading the data.
            return {**inputs, 'position_ids': pos.clamp_min(0)}
        # A single row may be packed: only here is the data-dependent guard worth a sync.
        if not bool((pos < 0).any()) or bool((ref == 0).sum(dim=-1).max() > 1):
            return inputs
        return {**inputs, 'position_ids': pos.clamp_min(0)}

    def _compute_precision_autocast(self):
        """Run a full-parameter fp32 actor's forward in the mixed-precision compute dtype.

        RL actors pin fp32 master weights; a LoRA policy already gets bf16 compute from the
        strategy and must be left untouched. A full-parameter critic on the eval/forward_only
        path would run fp32 into flash_attention_2 (fp16/bf16 only), so gate the autocast on
        full-parameter fp32 storage.
        """
        amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(self.mixed_precision)
        if amp_dtype is None:
            return contextlib.nullcontext()
        param = next(self.model.parameters(), None)
        if param is None or param.dtype != torch.float32:
            return contextlib.nullcontext()
        base = self.strategy.unwrap_model(self.model)
        if isinstance(base, PeftModel):
            return contextlib.nullcontext()
        if not getattr(self, '_precision_autocast_logged', False):
            self._precision_autocast_logged = True
            logger.info(
                'compute_precision_autocast: full-param fp32 storage -> %s compute (strategy=%s, mixed_precision=%s)',
                amp_dtype,
                type(self.strategy).__name__, self.mixed_precision)
        return torch.autocast(device_type=param.device.type, dtype=amp_dtype)

    def _forward_with_task_readout(self, unwrapped_model, task, inputs, adapter_name=None):
        """Model call for tasks whose registry row carries a readout kind (``TaskSpec.readout``).

        A load-time custom execution (``task_forward``) takes the normal call. An attachable head
        (``task_head``) is fed by a ONE-SHOT forward hook inside the module call, i.e. inside the
        strategy wrap, so DDP's reducer sees the head parameters used (a head invoked outside the
        wrapper would be dropped from gradient reduction). The head resolves PER CALL: adapter-
        specific first (``head_for``), single attached head as fallback. A seq_cls model that
        builds its own head takes the normal call (the task's context patch surfaces it).
        """
        spec = get_task_spec(task)
        inputs = self._strip_encoder_position_ids(unwrapped_model, inputs)
        inputs = self._clamp_padded_position_ids(inputs)
        if not spec.readout:
            return self.strategy.readout_forward(self.model, inputs)
        spec_obj = get_task_spec_obj(task)
        if getattr(unwrapped_model, 'task_forward', None) is not None:
            return self.strategy.readout_forward(self.model, inputs)
        if not spec_obj.carries_task_head(unwrapped_model):
            # A readout row without an attached head: loud failure for decision; the seq_cls family
            # falls back to its legacy in-model head (the context patch already surfaces it).
            if task == 'decision':
                spec_obj.head_for(unwrapped_model, adapter_name)  # raises: neither kind present
            return self.strategy.readout_forward(self.model, inputs)
        head = spec_obj.head_for(unwrapped_model, adapter_name)
        meta = inputs.pop('decision_meta', None)
        if meta is None and task == 'decision':
            raise ValueError(f'task {task!r} requires decision_meta in the batch (staged by its template _encode / '
                             'collate); got none.')
        if meta is not None and 'input_ids' not in meta:
            # Span-based decision heads locate their token spans on the collated (padded) ids, which
            # exist only here: after collation, before the model forward rebuilds its call kwargs.
            token_ids = inputs.get('input_ids')
            if token_ids is not None:
                meta = {**meta, 'input_ids': token_ids}
        inputs['return_dict'] = True
        if not head.encoder_backbone:
            inputs['output_hidden_states'] = True

        def _readout(module, args, kwargs, output):
            hidden_states = output.last_hidden_state if head.encoder_backbone else output.hidden_states[-1]
            if getattr(head, 'final_norm_hidden', False) and not head.encoder_backbone:
                # The CausalLM forward only exposes pre-norm hidden states; heads whose reference
                # readout consumes normed states get the final norm applied here.
                hidden_states = _backbone_final_norm(unwrapped_model)(hidden_states)
            lm_logits = output.logits if head.needs_lm_logits else None
            # The backbone's output dtype need not match its parameter dtype (autocast runs the final norm in
            # fp32); keep_fp32 heads carry fp32 parameters and upcast themselves, so align to the head dtype.
            head_dtype = next((p.dtype for p in head.parameters()), None)
            if head_dtype is not None:
                if hidden_states.dtype != head_dtype:
                    hidden_states = hidden_states.to(head_dtype)
                if lm_logits is not None and lm_logits.dtype != head_dtype:
                    lm_logits = lm_logits.to(head_dtype)
            out = head(hidden_states, lm_logits, meta)
            # Decision heads return their own ModelOutput; the seq_cls standard head returns a plain
            # tensor -- surface it as the logits dict the legacy per-token patch path produces.
            return {'logits': out} if torch.is_tensor(out) else out

        # Run the head before FSDP reshards its parameters and installs backward hooks
        # on the returned tensors, so both the forward and backward see the head.
        handle = unwrapped_model.register_forward_hook(_readout, with_kwargs=True, prepend=True)
        try:
            return self.strategy.readout_forward(self.model, inputs)
        finally:
            handle.remove()

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        """Call forward function and record the inputs and outputs.

        Args:
            inputs: The model inputs. Can be an encoded batch, or a list of `Trajectory`
            **kwargs:
                adapter_name: Lora adapter name.
                output_fields: Explicitly request channels (logps/values/entropies/logits/
                    embeddings/routed_experts), same contract as forward_only: derivation
                    follows the request instead of the loss's require_* flags, and a field
                    this forward cannot produce fails loudly.
        Returns:
            The output of the model forward.
        """
        inputs, kwargs = self._rollout_features(inputs, kwargs, lift=False)
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        temperature = float(kwargs.pop('temperature', 1.0))
        sampling_masks = kwargs.pop('sampling_masks', None)
        return_logits = kwargs.pop('return_logits', False)
        # Explicit channel request on the TRAINING path, same contract as forward_only: pop it here
        # or it silently no-ops and leaks into forward_kwargs / metric kwargs.
        output_fields = frozenset(kwargs.pop('output_fields', None) or ())
        task = kwargs.pop('task', 'causal_lm')
        loss_key = kwargs.pop('loss_key', None)
        optimizer_config = self.optimizer_group[adapter_name]
        self._fill_deepspeed_auto(kwargs)
        self._lazy_wrap_model()
        if not inputs:
            raise ValueError('inputs empty, check your DataLoader outputs')
        self.model.train()
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        processor: InputProcessor = optimizer_config.processor
        loss_instance = optimizer_config.get_loss(loss_key)
        enable_sampling_replay = getattr(loss_instance, 'enable_sampling_replay', False)
        if enable_sampling_replay:
            if sampling_masks is None:
                raise ValueError('sampling_masks are required when sampling replay is enabled')
            cp_world_size = self.device_mesh.cp_world_size if self.device_mesh is not None else 1
            if getattr(self, '_enable_sp', False) or cp_world_size > 1:
                raise ValueError('sampling replay does not support sequence or context parallelism')
        assert isinstance(processor, InputProcessor), 'Set a correct `InputProcessor` before forwarding'
        inputs: Dict[str, Any] = processor(
            inputs,
            hf_config=self.hf_config,
            enable_sp=getattr(self, '_enable_sp', False),
            gdn_padding_free_enabled=self._gdn_padding_free_enabled,
        )
        if self.sp_strategy is not None:
            inputs = self.sp_strategy.prepare_model_inputs(
                inputs, token_labels=processor.token_level_labels(task), padding_free=processor.padding_free)
        sequence_layout = inputs.pop('_sequence_layout', None)
        labels: torch.Tensor = inputs.pop('labels', None)
        loss_scale = inputs.pop('loss_scale', None)
        channel = inputs.pop('channel', None)
        # Not a model argument; the loss reads it back off `inputs` further down.
        completion_mask = inputs.pop('completion_mask', None)
        replay_metadata = replay_loss_mask = replay_masked_labels = None
        if enable_sampling_replay:
            replay_loss_mask, replay_masked_labels, replay_metadata = _prepare_sampling_replay(
                labels=labels,
                sampling_masks=sampling_masks,
                temperature=temperature,
                vocab_size=_get_vocab_size(self.hf_config),
                allow_packed_masks=(processor.padding_free
                                    or processor._is_packed_position_ids(inputs.get('position_ids'))),
            )
        optimizer_config.accumulate_metrics(True)

        # Routing replay: the driver passes the MODE scalar; the model layer owns the mode->action
        # mapping (the training forward always REPLAYS, so missing routed_experts fails loudly).
        router_replay_mode = kwargs.pop('router_replay_mode', None)
        router_replay_manual_cleanup = kwargs.pop('router_replay_manual_cleanup', False)
        routed_experts = inputs.pop('routed_experts', None)
        replay_mask = inputs.pop('replay_mask', None)
        batch_size = labels.shape[0] if labels is not None else (
            inputs['input_ids'].shape[0] if 'input_ids' in inputs else 1)
        from .moe.router_replay import RouterReplay
        rr = self._router_replay(
            RouterReplay.resolve_router_replay_mode(router_replay_mode),
            routed_experts=routed_experts,
            batch_size=batch_size,
            manual_cleanup=router_replay_manual_cleanup,
            replay_mask=replay_mask)

        # Per-forward task patches probe attributes DDP-wrapped models do not forward -- resolve on
        # the unwrapped module; hooks registered there still fire through the wrapper's forward.
        unwrapped_model = self.strategy.unwrap_model(self.model)
        loss_require_logits, loss_require_entropy, loss_require_logps = _derive_logps_flags(
            loss_instance, output_fields)
        use_fused_logps = _use_fused_logps(self._fused_log_probs, unwrapped_model, task, loss_instance, labels,
                                           return_logits, output_fields, enable_sampling_replay, loss_require_logps,
                                           loss_require_logits)
        # The per-group multimodal pre-forward hook fires on every group's forward; the context tells
        # it which group this call selected (otherwise it falls back to the default group's template).
        with get_task_spec_obj(task).transformers_context(unwrapped_model, template=optimizer_config.template), \
                _fused_head_context(unwrapped_model, loss_instance, labels,
                                    return_logits or {'logits', 'logps', 'entropies', 'values'}.intersection(
                                        output_fields) or enable_sampling_replay, use_fused_logps), \
                _resolve_mm_graph_context(unwrapped_model, optimizer_config.template), \
                self._mm_forward_context(optimizer_config), self._compute_precision_autocast():
            with self.sp_strategy.context() if self.sp_strategy is not None else contextlib.nullcontext():
                # Without gradient checkpointing use_cache stays True, and Transformers skips
                # detecting padding-free packed sequences whenever a KV cache exists.
                outputs = self._forward_with_task_readout(unwrapped_model, task, inputs, adapter_name)

        recorded_routing = rr.finish()

        self._restore_loss_inputs(inputs, labels, loss_scale, channel, completion_mask)
        if sequence_layout is not None:
            inputs['_sequence_layout'] = sequence_layout
        outputs = self._postprocess_forward_outputs(
            outputs,
            labels=labels,
            task=task,
            temperature=temperature,
            sampling_masks=sampling_masks,
            return_logits=return_logits,
            loss_instance=loss_instance,
            replay=(replay_loss_mask, replay_masked_labels, replay_metadata) if enable_sampling_replay else None,
            output_fields=output_fields,
            fused_logps=use_fused_logps,
        )
        return self._finalize_forward_outputs(
            inputs,
            outputs,
            processor=processor,
            task=task,
            optimizer_config=optimizer_config,
            is_training=True,
            forward_kwargs={
                **kwargs, '_metric_loss_key': loss_key
            },
            loss_instance=loss_instance,
            return_logits=return_logits,
            recorded_routing=recorded_routing,
            output_fields=output_fields,
        )

    # lazy_collect follows the global default (True): callers that read the output call .result()
    # first; ref-only pipelines hand the handle downstream, which collects it where consumed.
    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    @timed
    def forward_only(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        """Call forward function without grad and record the inputs and outputs.

        Args:
            inputs: The model inputs. Can be an encoded batch, or a list of `Trajectory`
            **kwargs:
                adapter_name: Lora adapter name.
                disable_lora: If True, disable LoRA and use base model for inference.
                micro_batch_size: Maximum samples per local micro-batch (fixed-count slicing).
                dynamic_batching: Pack samples under max_tokens_per_micro_batch.
                max_tokens_per_micro_batch: Token budget required for dynamic batching.
                packing_algorithm: Dynamic packing strategy, 'ffd' (default) or 'kk'.
                micro_batch_order: Execution order of the planned micro-batches: 'none'
                    (default) keeps plan order, 'descending' runs heavy batches first,
                    'ends_small' also parks light batches at both ends; merged outputs
                    keep sample order regardless.
                output_frame: 'sequence' (default) keeps the full-length tensor channels;
                    'response' projects the public return onto per-sample response rows
                    (logps/values/entropies as Python numeric lists aligned with
                    response_token_ids, frames declared in field_frames). The internal
                    training chain is never reshaped.
                output_fields: Explicitly request channels (logps/values/entropies/logits/
                    embeddings/routed_experts); derivation follows the request instead of the
                    loss's require_* flags. Requesting a field this forward cannot produce
                    fails loudly.
                _stash_fields: Internal response-frame channels to lift to worker-side object
                    references so a heavy forward result is not serialized twice by a caller.
                _keep_logits_on_device: Internal flag requesting device IPC transport for
                    response logits; ignored when the platform cannot provide it.
        Returns:
            The output of the model forward.
        """
        stash_fields = tuple(kwargs.pop('_stash_fields', ()) or ())
        if kwargs.get('_keep_logits_on_device'):
            from twinkle.utils.ipc import cuda_ipc_supported

            if not cuda_ipc_supported():
                kwargs.pop('_keep_logits_on_device', None)
        keep_logits_on_device = bool(kwargs.get('_keep_logits_on_device', False))
        config = MicroBatchConfig.from_kwargs(kwargs)
        _, output_fields, _ = self.resolve_output_frame_request(kwargs)
        if output_fields is not None:
            # tuple rides dispatch untouched: a list would be sliced as a batch dimension.
            kwargs['output_fields'] = tuple(output_fields)
        response_rows = self._capture_response_rows(inputs)
        inputs, kwargs = self._rollout_features(inputs, kwargs, lift=False)
        if response_rows is not None:
            # Row identity for the response projection, captured before the feature split.
            kwargs['_response_rows'] = response_rows
        # Kept IN kwargs on purpose: the callees below pop it themselves, and head_for needs the
        # CALL's adapter, not the default group.
        optimizer_config = self.optimizer_group[kwargs.get('adapter_name', self._get_default_group())]
        inputs = self._prepare_forward_only_inputs(inputs, optimizer_config)
        if config is None and is_precollated(inputs):
            config = MicroBatchConfig(micro_batch_size=1)
        if config is None:
            result = self._forward_only_single(inputs=inputs, optimizer_config=optimizer_config, **kwargs)
        else:
            result = self._forward_only_micro_batches(
                inputs=inputs, config=config, optimizer_config=optimizer_config, **kwargs)
        if stash_fields:
            if keep_logits_on_device and result.get('logits') is not None and all(
                    isinstance(row, torch.Tensor) and row.device.type == 'cuda' for row in result['logits']):
                from twinkle.utils.ipc import export_cuda_ipc_rows
                result['logits'] = export_cuda_ipc_rows(result['logits'])
            from twinkle.infra.dispatch import _stash_channels
            result = _stash_channels(result, stash_fields)
        return result

    def _prepare_forward_only_inputs(self, inputs, optimizer_config):
        """Normalize and encode the local batch once, before optional micro-batching."""
        if isinstance(inputs, dict):
            inputs = [inputs]
        if not inputs:
            raise ValueError('inputs empty, check your DataLoader outputs')
        if self._not_encoded(inputs[0]):
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        if not inputs:
            raise ValueError('encoded inputs empty, check your template outputs')
        return inputs

    def _forward_only_micro_batches(self, *, inputs, config, optimizer_config, **kwargs):
        """Execute a local micro-batch plan and restore the complete return value.

        Each micro-batch runs the full single-batch path; ``merge_micro_batch_outputs`` reassembles
        the sample-ordered return, reducing ``aux_loss`` with the loss's micro-batch scales.
        Parallel-list kwargs are sliced by ``select_batch`` alongside the inputs.
        """
        spec = get_task_spec(kwargs.get('task', 'causal_lm'))
        if spec.readout and not spec.token_level_labels:
            # Record-level readouts (decision always; seq_cls only with an attached head) organize
            # meta per RECORD: the sample-level split would desynchronize them from the logits.
            _task = kwargs.get('task', 'causal_lm')
            if _task == 'decision' or get_task_spec_obj(_task).carries_task_head(
                    self.strategy.unwrap_model(self.model)):
                raise NotImplementedError(
                    'micro-batching (micro_batch_size / max_tokens_per_micro_batch) is not yet supported for '
                    'readout tasks (decision): their labels and decision_meta are organized per RECORD, not per '
                    'sample, so the sample-level split here would desynchronize them from the micro-batch '
                    'logits. Run the whole batch in one forward (the default), or use the megatron backend, '
                    'whose collate splits at record level.')
        plan = self._build_micro_batch_plan(inputs, config, optimizer_config)
        batches = []
        for indices in plan:
            # Control scalars/tuples never slice with the samples; a field tuple whose length
            # happens to equal the batch size would otherwise be cut by select_batch.
            micro_kwargs = {
                key: (value if key in ('output_frame', 'output_fields') else select_batch(value, indices, len(inputs)))
                for key, value in kwargs.items()
            }
            outputs = self._forward_only_single(
                inputs=[inputs[index] for index in indices],
                optimizer_config=optimizer_config,
                **micro_kwargs,
            )
            batches.append(dict(outputs))
        micro_batch_scales = None
        if any(output.get('aux_loss') is not None for output in batches):
            loss_instance = optimizer_config.get_loss(kwargs.get('loss_key'))
            micro_batch_scales = [loss_instance.micro_batch_scale(inputs, indices) for indices in plan]
        merge_plan = plan
        counts = precollated_sample_counts(inputs)
        if counts is not None:
            merge_plan = []
            offset = 0
            for indices in plan:
                sample_count = sum(counts[index] for index in indices)
                merge_plan.append(list(range(offset, offset + sample_count)))
                offset += sample_count
        return merge_micro_batch_outputs(
            batches, merge_plan, task=kwargs.get('task', 'causal_lm'), micro_batch_scales=micro_batch_scales)

    def _forward_only_single(self, *, inputs, optimizer_config, **kwargs):
        """Run one evaluation micro-batch (or, without micro-batching, the whole batch)."""
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        disable_lora = kwargs.pop('disable_lora', False)
        temperature = float(kwargs.pop('temperature', 1.0))
        sampling_masks = kwargs.pop('sampling_masks', None)
        return_logits = kwargs.pop('return_logits', False)
        task = kwargs.pop('task', 'causal_lm')
        loss_key = kwargs.pop('loss_key', None)
        output_frame = kwargs.pop('output_frame', 'sequence')
        output_fields = frozenset(kwargs.pop('output_fields', None) or ())
        response_rows = kwargs.pop('_response_rows', None)
        keep_logits_on_device = bool(kwargs.pop('_keep_logits_on_device', False))
        if keep_logits_on_device:
            from twinkle.utils.ipc import cuda_ipc_supported

            keep_logits_on_device = cuda_ipc_supported()
        # Accepted for backend parity with Megatron's empty-loss probe; this path never calls the
        # loss, so just pop it so it does not linger in eval_status.forward_kwargs.
        kwargs.pop('compute_loss', None)
        self._fill_deepspeed_auto(kwargs)
        self._lazy_wrap_model()
        if not getattr(self, '_eval_mode', False) and self.model.training:
            self.model.eval()
        with torch.no_grad():
            processor: InputProcessor = optimizer_config.processor
            assert isinstance(processor, InputProcessor), 'Set InputProcessor correctly before forwarding'
            loss_instance = optimizer_config.get_loss(loss_key)
            enable_sampling_replay = getattr(loss_instance, 'enable_sampling_replay', False)
            if enable_sampling_replay:
                if sampling_masks is None:
                    raise ValueError('sampling_masks are required when sampling replay is enabled')
                cp_world_size = self.device_mesh.cp_world_size if self.device_mesh is not None else 1
                if getattr(self, '_enable_sp', False) or cp_world_size > 1:
                    raise ValueError('sampling replay does not support sequence or context parallelism')
            inputs: Dict[str, Any] = processor(
                inputs,
                hf_config=self.hf_config,
                enable_sp=getattr(self, '_enable_sp', False),
                gdn_padding_free_enabled=self._gdn_padding_free_enabled,
            )
            if self.sp_strategy is not None:
                inputs = self.sp_strategy.prepare_model_inputs(
                    inputs, token_labels=processor.token_level_labels(task), padding_free=processor.padding_free)
            sequence_layout = inputs.pop('_sequence_layout', None)
            labels = inputs.pop('labels', None)
            loss_scale = inputs.pop('loss_scale', None)
            channel = inputs.pop('channel', None)
            # Not a model argument; the loss reads it back off `inputs` further down.
            completion_mask = inputs.pop('completion_mask', None)
            replay_metadata = replay_loss_mask = replay_masked_labels = None
            if enable_sampling_replay:
                packed_position_ids = processor._is_packed_position_ids(inputs.get('position_ids'))
                replay_loss_mask, replay_masked_labels, replay_metadata = _prepare_sampling_replay(
                    labels=labels,
                    sampling_masks=sampling_masks,
                    temperature=temperature,
                    vocab_size=_get_vocab_size(self.hf_config),
                    allow_packed_masks=processor.padding_free or packed_position_ids,
                )
            optimizer_config.accumulate_metrics(False)
            unwrapped_model = self.strategy.unwrap_model(self.model)

            # Routing replay: the driver passes the MODE scalar; allow_record makes an R2 capture pass
            # (a forward_only whose inputs carry no routing yet) RECORD here.
            router_replay_mode = kwargs.pop('router_replay_mode', None)
            router_replay_manual_cleanup = kwargs.pop('router_replay_manual_cleanup', False)
            routed_experts = inputs.pop('routed_experts', None)
            replay_mask = inputs.pop('replay_mask', None)
            batch_size = labels.shape[0] if labels is not None else (
                inputs['input_ids'].shape[0] if 'input_ids' in inputs else 1)
            from .moe.router_replay import RouterReplay
            rr = self._router_replay(
                RouterReplay.resolve_router_replay_mode(router_replay_mode, allow_record=True),
                routed_experts=routed_experts,
                batch_size=batch_size,
                manual_cleanup=router_replay_manual_cleanup,
                replay_mask=replay_mask)

            lora_ctx = (
                unwrapped_model.disable_adapter()
                if disable_lora and isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
            loss_require_logits, loss_require_entropy, loss_require_logps = _derive_logps_flags(
                loss_instance, output_fields)
            use_fused_logps = _use_fused_logps(self._fused_log_probs, unwrapped_model, task, loss_instance, labels,
                                               return_logits, output_fields, enable_sampling_replay, loss_require_logps,
                                               loss_require_logits)
            # unwrapped on purpose: task patches probe attributes DDP does not forward; the per-group
            # multimodal hook resolves its group from adapter_name just the same.
            with get_task_spec_obj(task).transformers_context(unwrapped_model, template=optimizer_config.template), \
                    _fused_head_context(unwrapped_model, loss_instance, labels,
                                        return_logits or {'logits', 'logps', 'entropies', 'values'}.intersection(
                                            output_fields) or enable_sampling_replay, use_fused_logps), \
                    lora_ctx, self._mm_forward_context(optimizer_config), self._compute_precision_autocast():
                with self.sp_strategy.context() if self.sp_strategy is not None else contextlib.nullcontext():
                    # In eval mode use_cache defaults to True, and Transformers skips detecting
                    # padding-free packed sequences whenever a KV cache exists.
                    outputs = self._forward_with_task_readout(unwrapped_model, task, inputs, adapter_name)

            recorded_routing = rr.finish()

            self._restore_loss_inputs(inputs, labels, loss_scale, channel, completion_mask)
            if sequence_layout is not None:
                inputs['_sequence_layout'] = sequence_layout
            outputs = self._postprocess_forward_outputs(
                outputs,
                labels=labels,
                task=task,
                temperature=temperature,
                sampling_masks=sampling_masks,
                return_logits=return_logits,
                loss_instance=loss_instance,
                replay=(replay_loss_mask, replay_masked_labels, replay_metadata) if enable_sampling_replay else None,
                output_fields=output_fields,
                fused_logps=use_fused_logps,
            )
            return self._finalize_forward_outputs(
                inputs,
                outputs,
                processor=processor,
                task=task,
                optimizer_config=optimizer_config,
                is_training=False,
                forward_kwargs={
                    **kwargs, '_metric_loss_key': loss_key
                },
                loss_instance=loss_instance,
                return_logits=return_logits,
                recorded_routing=recorded_routing,
                output_frame=output_frame,
                output_fields=output_fields,
                response_rows=response_rows,
                keep_logits_on_device=keep_logits_on_device,
            )

    @remote_function(dispatch='slice_dp', collect='dp_flatten', lazy_collect=False)
    def generate(
        self,
        inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        return_encoded: bool = False,
        use_base_model: bool = False,
        adapter_paths: Optional[List[Optional[str]]] = None,
        strict: bool = True,
    ) -> List[SampleResponse]:
        """Generate completions on the weights this model already holds, inside its own workers.

        The target a TransformersSampler facade forwards to when built with ``model=``: a
        ``TransformersEngine`` is wrapped around the live weights per call, so sampling during
        training needs no second copy or weight sync.

        ``dispatch='slice_dp'`` splits inputs across data ranks; ``collect='dp_flatten'`` dedups
        ranks sharing a shard and flattens in input order. ``inputs`` must be a *list* -- a bare
        Trajectory dict would be recursed into by the slicing.

        Args:
            inputs: A list of encoded ``InputFeature`` rows, or of ``Trajectory`` rows to encode first
                (which requires ``set_template`` to have been called, since the engine also needs the
                template's tokenizer to left-pad prompts and decode completions).
            sampling_params: A ``SamplingParams`` or a dict for ``SamplingParams.from_dict``.
                ``max_tokens == 0`` means score-only, matching the vLLM backend and
                :meth:`TransformersSampler.sample`: one token is generated and discarded so the prompt
                gets its logprobs.
            adapter_name: Selects the optimizer group / template to encode with, exactly as
                :meth:`forward_only` does. Defaults to the only group, else the active one.
            adapter_path: Rejected. See below.
            return_encoded: Accepted for signature parity with the sampler; the encoded feature is always
                attached to each sequence as ``new_input_feature``, so there is nothing extra to return.
            use_base_model: Ignore the active peft adapter for this call, generating from the base weights
                (via ``disable_adapter()``, the same mechanism ``forward_only``'s ``disable_lora`` uses).
            adapter_paths: Rejected. See below.
            strict: When False, an input that fails to encode or generate yields an empty ``SampleResponse``
                with ``stop_reason='error'`` instead of aborting the batch, preserving positions so one bad
                row cannot discard a long rollout.

        Returns:
            One ``SampleResponse`` per input, in input order, each holding ``num_samples`` sequences.
        """
        # Deferred: the model package must not import the sampler package at module load (it would be a
        # cycle), and both are only needed once generation is actually requested.
        from twinkle.sampler import generation
        from twinkle.sampler.transformers_sampler.transformers_engine import TransformersEngine

        if adapter_path is not None or adapter_paths is not None:
            # Loading an external adapter onto live training weights would wrap a second PeftModel;
            # sample as-is (or base via use_base_model), or use TransformersSampler(model_id=...).
            raise NotImplementedError(
                'TransformersModel.generate samples the weights this model already holds; it cannot load '
                'an external adapter_path on top of a live training model. Drop adapter_path/adapter_paths '
                'to sample the current (or, with use_base_model=True, the base) weights, or use a '
                'TransformersSampler(model_id=...) for a separate adapter.')

        adapter_name = adapter_name or self._get_default_group()
        template = self.optimizer_group[adapter_name].template
        if template is None:
            raise ValueError('Set a template with set_template() before generate(): a Trajectory input '
                             'needs it to encode, and the engine needs its tokenizer to pad and decode.')
        inputs_list = [inputs] if isinstance(inputs, dict) else list(inputs)
        if not inputs_list:
            return []
        if isinstance(sampling_params, dict):
            params = SamplingParams.from_dict(sampling_params)
        elif sampling_params is None:
            params = SamplingParams()
        else:
            params = sampling_params
        logprobs_only = params.max_tokens == 0
        if logprobs_only:
            params = copy(params)
            params.max_tokens = 1

        self._lazy_wrap_model()
        self.model.eval()
        unwrapped_model = self.strategy.unwrap_model(self.model)
        # FSDP2 keeps .generate on self.model and its all-gather hooks must run; a DDP/DeepSpeed
        # wrapper has no .generate, so fall back to the unwrapped module.
        generation_target = self.model if hasattr(self.model, 'generate') else unwrapped_model
        engine = TransformersEngine(self.tokenizer_id, model=generation_target, tokenizer=template.tokenizer)

        encoded, failures = generation.encode_all(template, inputs_list, logprobs_only=logprobs_only, strict=strict)
        results: List[Optional[SampleResponse]] = [None] * len(inputs_list)
        for index, response in failures.items():
            results[index] = response
        pending = [index for index in range(len(inputs_list)) if results[index] is None]

        def call_batch(prompts, extra):
            # Drive the engine's synchronous core inline: no event loop to keep responsive, Ray
            # forbids asyncio.run, and batch_sample's thread hop would bind its lock to a wrong loop.
            return engine.generate_batch(
                prompts,
                params,
                num_samples=params.num_samples,
                logprobs=params.logprobs is not None,
                include_prompt_logprobs=params.prompt_logprobs is not None,
                topk_prompt_logprobs=params.prompt_logprobs or 0,
                extra_model_inputs=extra or None,
            )

        lora_ctx = (
            unwrapped_model.disable_adapter()
            if use_base_model and isinstance(unwrapped_model, PeftModel) else contextlib.nullcontext())
        with lora_ctx, self._generate_precision_context(generation_target):
            for chunk in generation.chunks(pending, _GENERATION_MAX_BATCH_SIZE):
                for index, response in zip(
                        chunk, generation.run_chunk(chunk, encoded, call_batch, template=template, strict=strict)):
                    results[index] = response

        generation.attach_features(template, results, encoded, logprobs_only=logprobs_only)
        return [r if r is not None else generation.error_response(encoded.get(i, {})) for i, r in enumerate(results)]

    @contextlib.contextmanager
    def _generate_precision_context(self, model):
        """Run generate/score in the model's STORAGE precision, matching ``forward_only``.

        accelerate's compute-dtype autocast wrapper is numerically redundant for native families
        but changes remote-code vision ops, so rollouts would score a different distribution than
        the eval/KL forward. When storage == compute dtype, restore the pre-wrap forward for the
        call (module hooks still run); fp32 master weights keep the wrapper (flash-attention
        rejects fp32).
        """
        amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(self.mixed_precision)
        original = getattr(model, '_original_forward', None)
        param = next(model.parameters(), None)
        if amp_dtype is None or original is None or param is None or param.dtype != amp_dtype:
            yield
            return
        current = model.forward
        model.forward = original
        try:
            yield
        finally:
            model.forward = current

    def generate_stream(self, *args, **kwargs):
        """Refuse streaming in-place generation rather than half-build it.

        Streaming would have to merge per-rank token streams through the remote boundary in
        lockstep. Deliberately a plain method, not a generator, so the refusal fires at the call
        site (same choice as MegatronModel.generate_stream).
        """
        raise NotImplementedError(
            'TransformersModel.generate does not stream: generation is sliced across data-parallel '
            'workers and collected as a batch. Call generate() for the whole completion, or use a '
            'TransformersSampler(model_id=...) whose sample_stream runs on a single engine.')

    # slice_dp, like forward / forward_only: caller-supplied loss INPUTS are row-aligned with the
    # recorded inputs; the default 'slice' would misalign them under Ulysses SP.
    @remote_function(dispatch='slice_dp', collect='mean')
    @timed
    def calculate_loss(self,
                       loss_key: Optional[str] = None,
                       loss_weight: float = 1.0,
                       global_normalizer: Optional[torch.Tensor] = None,
                       defer_scalar: bool = False,
                       **kwargs):
        """Calculate one selected loss, optionally pre-normalized for a multi-RPC transaction.

        ``defer_scalar`` returns the device loss tensor and keeps ``num_tokens`` as a tensor so a
        training step that discards outputs can postpone host synchronization to metric collection.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        loss_instance: Loss = optimizer_config.get_loss(loss_key)
        assert isinstance(loss_instance, Loss), 'Set a loss_instance before calculating loss'
        is_training = optimizer_config.last_forward_training
        if is_training is None:
            is_training = self.model.training
        status = optimizer_config.train_status if is_training else optimizer_config.eval_status
        inputs = status.inputs
        outputs = status.outputs
        assert inputs is not None and outputs is not None, 'Cannot calculate loss of empty inputs and outputs'
        kwargs = materialize_transport_kwargs(kwargs, outputs, inputs)
        result = loss_instance(inputs, outputs, **kwargs)
        main_loss = result['loss']
        raw_counts = result['num_tokens']
        counts = raw_counts
        if global_normalizer is not None:
            dp_world_size = self.device_mesh._get_dp_fsdp_world_size() if self.device_mesh is not None else 1
            normalizer = torch.as_tensor(global_normalizer, device=main_loss.device, dtype=torch.float32)
            objective_scale = float(loss_weight) * dp_world_size / normalizer.clamp(min=1)
            counts = None
        else:
            objective_scale = float(loss_weight)
            if torch.is_tensor(counts):
                counts = counts.clamp(min=1)
            elif not counts:
                counts = torch.tensor(1, device=main_loss.device)

        raw_dp_fsdp_world_size = self.device_mesh._get_dp_fsdp_world_size() if self.device_mesh is not None else 1
        if counts is not None:
            counts = counts / raw_dp_fsdp_world_size
            if defer_scalar:
                status.num_tokens = status.num_tokens + (counts.detach() if hasattr(counts, 'detach') else counts)
            else:
                status.num_tokens += counts.item()
        # Scale the incoming loss BEFORE adding it to the running total, so a second calculate_loss
        # on the same status does not rescale the already-scaled accumulator.
        status.loss_value = status.loss_value + main_loss * objective_scale
        outputs['loss'] = status.loss_value
        outputs['num_tokens'] = raw_counts.detach() if hasattr(raw_counts, 'detach') else raw_counts
        status.loss_reduction = 'mean' if global_normalizer is not None else getattr(loss_instance, 'reduction', 'mean')
        if result.get('channel_loss') is not None:
            outputs['channel_loss'] = result['channel_loss']
        if defer_scalar:
            return status.loss_value
        return status.loss_value.item()

    @remote_function()
    def backward(self, increment_step: bool = True, sync_gradients: Optional[bool] = None, **kwargs):
        """Backward propagation with explicit step and synchronization controls."""
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        loss_value = optimizer_config.train_status.loss_value
        assert loss_value is not None, 'Do forwarding and calculating loss before backward'
        scaler = optimizer_config.scaler
        # A strategy that owns the update does its own loss scaling (DeepSpeed scales inside
        # engine.backward); a GradScaler beside it would scale twice and read never-unscaled grads.
        if scaler is None and self.mixed_precision == 'fp16' and not self.strategy.owns_update_step():
            self.set_grad_scaler(adapter_name=adapter_name)
            scaler = optimizer_config.scaler

        if increment_step:
            optimizer_config.cur_step += 1
        should_sync = (
            optimizer_config.do_grad_sync(kwargs.get('gradient_accumulation_steps'))
            if sync_gradients is None else bool(sync_gradients))
        # An engine-owning strategy manages gradient synchronization itself; entering no_sync beside
        # it trips DeepSpeed's reentry assertion at ZeRO-1 (gradients not partitioned there).
        no_sync_ctx = (
            contextlib.nullcontext() if self.strategy.owns_update_step() else _no_sync_context(self.model, should_sync))

        router_replay_mode = kwargs.pop('router_replay_mode', None)
        rr = None
        if router_replay_mode not in (None, 'disabled'):
            from .moe.router_replay import RouterReplay, RouterReplayAction
            RouterReplay.resolve_router_replay_mode(router_replay_mode)
            rr = self._router_replay(RouterReplayAction.REPLAY_BACKWARD)

        with no_sync_ctx:
            if self.strategy.owns_update_step():
                self.strategy.engine_backward(self.model, loss_value, sync_gradients=should_sync)
            elif scaler is not None:
                scaler.scale(loss_value).backward()
            else:
                loss_value.backward()
        if rr is not None:
            rr.finish()
        optimizer_config.train_status.loss_value = None

    def _build_micro_batch_plan(self, inputs, config, optimizer_config):
        """Plan the local micro-batches; under data parallelism every rank agrees on the count.

        Dynamic plans can differ across ranks; ``agree_micro_batch_count`` raises their minimum
        count until every rank agrees, and fails when no common count exists.
        """
        processor = optimizer_config.processor
        assert isinstance(processor, InputProcessor), 'Set a correct `InputProcessor` before forwarding'
        if is_precollated(inputs):
            return [[index] for index in range(len(inputs))]
        optimizer_config._ensure_dp_group()
        dp_group = optimizer_config._dp_group
        if dp_group is None:
            return plan_micro_batches(inputs, config, padding_free=processor.padding_free)
        return agree_micro_batch_count(
            lambda min_micro_batches: plan_micro_batches(
                inputs, config, padding_free=processor.padding_free, min_micro_batches=min_micro_batches),
            config=config,
            dp_group=dp_group,
            input_count=len(inputs))

    def _global_loss_normalizer(self, inputs, loss_instance, optimizer_config):
        local_normalizer = loss_instance.batch_normalizer(inputs)
        if local_normalizer is None:
            local_normalizer = 1.0
        optimizer_config._ensure_dp_group()
        return global_loss_normalizer(local_normalizer, optimizer_config._dp_group, Platform.get_local_device())

    def _forward_backward_micro_batch(
        self,
        *,
        inputs,
        optimizer_config,
        loss_key,
        loss_weight,
        global_normalizer,
        loss_scale,
        sync_gradients,
        increment_step,
        defer_scalar=False,
        **kwargs,
    ):
        # DDP must see no_sync during the forward as well as the backward.
        no_sync = (
            contextlib.nullcontext() if self.strategy.owns_update_step() else _no_sync_context(
                getattr(self, 'model', None), sync_gradients is not False))
        with no_sync:
            outputs = self.forward(
                inputs=inputs,
                loss_key=loss_key,
                router_replay_manual_cleanup=True,
                **kwargs,
            )
            previous_normalizer = optimizer_config.train_status.num_tokens
            loss = self.calculate_loss(
                loss_key=loss_key,
                loss_weight=loss_weight,
                global_normalizer=global_normalizer,
                defer_scalar=defer_scalar,
                **kwargs,
            )
            normalizer_delta = optimizer_config.train_status.num_tokens - previous_normalizer
            optimizer_config.train_status.loss_value = optimizer_config.train_status.loss_value * loss_scale
            optimizer_config.train_status.num_tokens = previous_normalizer + normalizer_delta * loss_scale
            outputs['loss'] = loss * loss_scale
            self.backward(
                increment_step=increment_step,
                sync_gradients=sync_gradients,
                **kwargs,
            )
        return outputs

    def _forward_backward_micro_batches(
        self,
        *,
        inputs,
        config,
        optimizer_config,
        loss_key,
        loss_weight,
        global_normalizer,
        sync_gradients,
        increment_step,
        defer_scalar=False,
        **kwargs,
    ):
        plan = self._build_micro_batch_plan(inputs, config, optimizer_config)
        loss_instance = optimizer_config.get_loss(loss_key)
        optimizer_config._ensure_dp_group()
        micro_batch_scales = sample_mean_micro_batch_scales(inputs, loss_instance, plan, optimizer_config._dp_group)
        loss_kwargs_per_mb = slice_loss_kwargs(loss_instance, inputs, kwargs, plan)
        total_loss = None if defer_scalar else 0.0
        outputs = {}
        for micro_batch_index, indices in enumerate(plan):
            micro_kwargs = loss_kwargs_per_mb[micro_batch_index]
            # Control scalars/tuples never slice with the samples: a field tuple whose length equals
            # the batch size would otherwise be cut by select_batch.
            for key in ('output_frame', 'output_fields'):
                if key in kwargs:
                    micro_kwargs[key] = kwargs[key]
            micro_loss_scale = micro_batch_scales[micro_batch_index]
            is_last_micro_batch = micro_batch_index == len(plan) - 1
            outputs = self._forward_backward_micro_batch(
                inputs=[inputs[index] for index in indices],
                optimizer_config=optimizer_config,
                loss_key=loss_key,
                loss_weight=loss_weight,
                global_normalizer=global_normalizer,
                loss_scale=micro_loss_scale,
                sync_gradients=sync_gradients if is_last_micro_batch else False,
                increment_step=increment_step and is_last_micro_batch,
                defer_scalar=defer_scalar,
                **micro_kwargs,
            )
            micro_loss = outputs.get('loss', 0.0)
            if defer_scalar:
                if hasattr(micro_loss, 'detach'):
                    micro_loss = micro_loss.detach()
                total_loss = micro_loss if total_loss is None else total_loss + micro_loss
            else:
                total_loss += float(micro_loss)
        outputs['loss'] = 0.0 if total_loss is None else total_loss
        return outputs

    def _forward_backward_single(
        self,
        *,
        inputs,
        loss_key,
        loss_weight,
        normalize_globally,
        sync_gradients,
        increment_step,
        defer_scalar=False,
        **kwargs,
    ):
        adapter_name = kwargs.get('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        if isinstance(inputs, dict):
            inputs = [inputs]
        if not inputs:
            raise ValueError('inputs empty, check your DataLoader outputs')
        if self._not_encoded(inputs[0]):
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            inputs = optimizer_config.template.batch_encode(inputs)

        loss_instance = optimizer_config.get_loss(loss_key)
        global_normalizer = (
            self._global_loss_normalizer(inputs, loss_instance, optimizer_config) if normalize_globally else None)
        micro_batch_config = MicroBatchConfig.from_kwargs(kwargs)
        if micro_batch_config is None and is_precollated(inputs):
            micro_batch_config = MicroBatchConfig(micro_batch_size=1)
        if micro_batch_config is not None:
            return self._forward_backward_micro_batches(
                inputs=inputs,
                config=micro_batch_config,
                optimizer_config=optimizer_config,
                loss_key=loss_key,
                loss_weight=loss_weight,
                global_normalizer=global_normalizer,
                sync_gradients=sync_gradients,
                increment_step=increment_step,
                defer_scalar=defer_scalar,
                **kwargs,
            )

        # loss_scale=1.0 makes the num_tokens/loss_value rescaling in the micro-batch body an identity,
        # so it is exactly the old inline forward -> calculate_loss -> backward chain.
        return self._forward_backward_micro_batch(
            inputs=inputs,
            optimizer_config=optimizer_config,
            loss_key=loss_key,
            loss_weight=loss_weight,
            global_normalizer=global_normalizer,
            loss_scale=1.0,
            sync_gradients=sync_gradients,
            increment_step=increment_step,
            defer_scalar=defer_scalar,
            **kwargs,
        )

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    @timed
    def forward_backward(
        self,
        *,
        inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]],
        loss_key: Optional[str] = None,
        loss_weight: float = 1.0,
        finalize_gradients: bool = True,
        **kwargs,
    ):
        """Run one homogeneous loss RPC and optionally finalize a two-RPC backward transaction."""
        return_outputs = kwargs.pop('return_outputs', True)
        _, output_fields, _ = self.resolve_output_frame_request(kwargs)
        if output_fields is not None:
            # tuple rides dispatch untouched: a list would be sliced as a batch dimension.
            kwargs['output_fields'] = tuple(output_fields)
        inputs, kwargs = self._rollout_features(inputs, kwargs, lift=True)
        adapter_name = kwargs.get('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        completing_pending = optimizer_config.pending_backward
        transactional = not finalize_gradients or completing_pending
        precollated_inputs = inputs if isinstance(inputs, list) else [inputs]
        if transactional and optimizer_config.get_loss(loss_key).sample_mean_micro_batches \
                and precollated_sample_counts(precollated_inputs) is not None:
            raise NotImplementedError('precollated preference batches require single-RPC forward_backward')
        optimizer_config.prepare_backward_transaction(finalize_gradients, loss_weight)
        requested_sync = kwargs.pop('sync_gradients', None)
        outputs = self._forward_backward_single(
            inputs=inputs,
            loss_key=loss_key,
            loss_weight=loss_weight,
            normalize_globally=transactional or self.strategy.owns_update_step(),
            sync_gradients=requested_sync if finalize_gradients else False,
            increment_step=finalize_gradients,
            defer_scalar=not transactional and not return_outputs,
            **kwargs,
        )
        if not transactional:
            if not return_outputs:
                return ModelOutput()
            return self._detach_outputs(outputs)

        metric_step = optimizer_config.cur_step - 1 if finalize_gradients else optimizer_config.cur_step
        optimizer_config.accumulate_metrics(True, include_default=False, metric_step=metric_step)
        status = optimizer_config.train_status
        status.inputs = None
        status.outputs = None
        total_loss = optimizer_config.record_transaction_loss(outputs.get('loss', 0.0), finalize_gradients)
        if not finalize_gradients:
            if not return_outputs:
                return ModelOutput()
            return self._detach_outputs(outputs)

        dp_world_size = self.device_mesh._get_dp_fsdp_world_size() if self.device_mesh is not None else 1
        status.num_tokens += 1.0 / dp_world_size
        status.inputs = {}
        status.outputs = ModelOutput(loss=total_loss)
        status.forward_kwargs = {}
        status.loss_reduction = 'mean'
        return ModelOutput(loss=total_loss)

    @remote_function()
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type=2, **kwargs):
        """ Clip the gradient norm

        Args:
            max_grad_norm: The maximum grad norm, default `1.0`.
            norm_type: Default `2`.
            **kwargs:
                adapter_name: Lora adapter name.
        Returns:
            Total norm of the parameter gradients (viewed as a single vector).
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('clip gradients')
        if not optimizer_config.do_grad_sync(kwargs.get('gradient_accumulation_steps')):
            return

        if self.strategy.owns_update_step():
            # The engine clipped inside the step it just performed and owns the norm it computed;
            # clipping again over ZeRO-partitioned parameters would be both wrong and a full gather.
            grad_norm = self.strategy.engine_grad_norm(self.model)
            optimizer_config._last_grad_norm = grad_norm
            optimizer_config.train_status.num_tokens = 0
            return grad_norm

        optimizer = optimizer_config.optimizer
        scaler = optimizer_config.scaler
        context = contextlib.nullcontext
        if self.device_mesh is not None and self.device_mesh.tp_world_size > 1:
            from torch.distributed.tensor.experimental import implicit_replication
            context = implicit_replication

        with context():
            if scaler is not None:
                scaler.unscale_(optimizer)

            optimizer_config._ensure_dp_group()
            num_tokens = optimizer_config.train_status.num_tokens
            if hasattr(num_tokens, 'detach'):
                num_tokens = num_tokens.detach().item()
            num_tokens = torch_util.gather_object([num_tokens], self.device_mesh, optimizer_config._dp_group)
            num_tokens = sum(num_tokens)
            parameters = list(self._get_trainable_parameters(adapter_name).values())

            ep_clip_kwargs = self.strategy.get_ep_clip_kwargs(self.model) if hasattr(
                self.strategy, 'get_ep_clip_kwargs') else {}

            grad_norm = normalize_and_clip_grad_norm(
                parameters,
                num_tokens=num_tokens,
                max_grad_norm=max_grad_norm,
                norm_type=norm_type,
                group=optimizer_config._dp_group,
                **ep_clip_kwargs,
            )
            optimizer_config._last_grad_norm = grad_norm
            optimizer_config.train_status.num_tokens = 0
            return grad_norm

    # No sync: an actor runs calls in submission order, so the next remote call observes the stepped
    # parameters; a failed step surfaces through the caller's unread-result check at its next call.
    @remote_function(dispatch='all', collect='first')
    @timed
    def clip_grad_and_step(self, max_grad_norm: float = 1.0, norm_type=2, return_metrics: bool = False, **kwargs):
        probe = os.environ.get('TWINKLE_STEP_DELTA_PROBE')
        # stepped=True at both loop-level sites: engine_backward already ran engine.step for this
        # step, so the engine's counter reads the step being digested, not the one before it.
        pre = self._digest_parameters('param') if probe else None
        # A loop-owning strategy has no engine counter, so it is told the step being digested;
        # _probe_step_no counts probes written, one behind the step in flight at these sites.
        probe_step = self.__dict__.get('_probe_step_no', 0) + 1
        master_pre = self.strategy.engine_master_digest(self.model, stepped=True, step=probe_step) if probe else None
        self.clip_grad_norm(max_grad_norm, norm_type, **kwargs)
        grad = self._digest_parameters('grad') if probe else None
        # Capture the lr this update consumes before lr_step advances the schedule, so the metric
        # record pairs step N's loss/grad_norm with step N's lr (not N+1's).
        adapter_name = kwargs.get('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config._last_lrs = list(optimizer_config._get_lr())
        self.step(**kwargs)
        if probe:
            self._write_step_probe(probe, pre, grad, master_pre=master_pre, **kwargs)
        self.zero_grad(**kwargs)
        self.lr_step(**kwargs)
        if return_metrics:
            return self.calculate_metric(True, **kwargs)

    @staticmethod
    def _shard(tensor):
        # FSDP2 moments/shards live per rank: digest the local shard (full_tensor() would all-gather,
        # a collective unusable from a per-rank probe); two runs are compared rank-wise.
        tensor = tensor.detach()
        return tensor.to_local() if hasattr(tensor, 'to_local') else tensor

    def _digest_parameters(self, kind: str):
        # Sync first: offload tiers refresh bf16 params via non_blocking copies, so an unsynced digest
        # mixes two states; post(N)/pre(N+1) straddle the write-back -- engine_master_digest is identity.
        Torch.synchronize()
        from twinkle.utils.torch_utils import bits_fingerprint
        out = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            tensor = param if kind == 'param' else param.grad
            if tensor is None:
                continue
            tensor = self._shard(tensor)
            numel = tensor.numel()
            if numel == 0:
                # ZeRO-3 ranks can hold an empty local shard; max()/norm() raise on zero-element
                # tensors, so an empty shard digests as zeros, keeping the key present for comparison.
                out[name] = {'agg': [0.0, 0.0, 0.0], 'bits': [0, 0], 'numel': 0, 'dtype': str(tensor.dtype)}
                continue
            bits = bits_fingerprint(tensor.detach().flatten())
            flat = tensor.detach().double().flatten()
            out[name] = {
                'agg': [float(flat.sum()), float(flat.abs().max()),
                        float(flat.norm())],
                # agg can show a difference but never agreement (cancelling/low-magnitude elements);
                # bits covers every element, so agreement over it establishes identity.
                'bits': bits,
                'numel': numel,
                'dtype': str(tensor.dtype),
            }
        return out

    @staticmethod
    def _innermost_optimizer(optimizer):
        """The object that actually holds the fused optimizer's own attributes.

        An engine-owned update wraps the optimizer more than once (wrapper -> ZeRO optimizer ->
        DeepSpeedCPUAdam); walk until an attribute appears instead of a fixed ``.optimizer`` depth.
        """
        current = optimizer
        for _ in range(4):
            if hasattr(current, 'adam_w_mode') or hasattr(current, 'opt_id'):
                return current
            inner = getattr(current, 'optimizer', None)
            if inner is None or inner is current:
                break
            current = inner
        return current

    def _write_step_probe(self, prefix, pre, grad, *, master_pre=None, **kwargs):
        # Answers which parameters received a different update: loss and global grad_norm are
        # aggregates that can match while a subset of parameters is updated wrongly.
        post = self._digest_parameters('param')
        # On an offload tier the parameters are only a bfloat16 view of the float32 master, so they read
        # identically before and after the step; the master digest is what shows the update landed.
        master_post = self.strategy.engine_master_digest(
            self.model, stepped=True, step=self.__dict__.get('_probe_step_no', 0) + 1)
        engine_step = self.strategy.take_engine_step_probe()
        rank = int(os.environ.get('RANK') or os.environ.get('LOCAL_RANK') or 0)
        step_no = self.__dict__.setdefault('_probe_step_no', 0) + 1
        self.__dict__['_probe_step_no'] = step_no
        # The optimizer lives on the OptimizerGroup selected by adapter name; resolve it the same way
        # step does so the probe reads the very object that was just stepped.
        adapter_name = kwargs.get('adapter_name', self._get_default_group())
        optimizer = self.optimizer_group[adapter_name].optimizer
        # Prefer the engine's completed-update counter: optimizer.state['step'] reads one ahead on
        # zero0 and is unreachable on ZeRO-3 (param_groups reference fp32 partitions).
        optimizer_step = None
        _counters = self.strategy.engine_counters(self.model)
        if _counters and 'global_steps' in _counters:
            optimizer_step = int(_counters['global_steps'])
        if optimizer_step is None:
            for group in optimizer.param_groups:
                for param in group['params']:
                    state = optimizer.state.get(param)
                    if state is not None and 'step' in state:
                        counter = state['step']
                        optimizer_step = int(counter.item()) if hasattr(counter, 'item') else int(counter)
                        break
                if optimizer_step is not None:
                    break
        # Loop-owned update: moments already overwritten, so this read is post-update (post(N) ==
        # pre(N+1)); engine-owned strategies bracket the step themselves (no eager .get default).
        if 'optim_moment_post' in engine_step:
            optim_moment_post = engine_step['optim_moment_post']
        elif engine_step:
            optim_moment_post = {}
        else:
            optim_moment_post = self.strategy.engine_optim_moment_digest(self.model, optimizer, step=step_no)
        inner_opt = self._innermost_optimizer(optimizer)
        record = {
            'rank':
            rank,
            'step_no':
            step_no,
            # The storage dtype locates a precision loss: bf16 params mean a narrowing copy at save;
            # fp32 params holding bf16-representable values mean the cast happened inside the load.
            'param_dtypes':
            sorted({str(t.dtype)
                    for t in self.model.parameters()}),
            'param_lane':
            self.strategy.param_lane_status(),
            'optimizer_step':
            optimizer_step,
            'lrs': [float(g.get('lr', 0.0)) for g in optimizer.param_groups],
            'weight_decays': [float(g.get('weight_decay', 0.0)) for g in optimizer.param_groups],
            'group_sizes': [len(g['params']) for g in optimizer.param_groups],
            # betas/eps live only in param_groups: a resume restoring state and lr can still step
            # with different bias correction or denominator.
            'betas': [tuple(g.get('betas', ())) for g in optimizer.param_groups],
            'eps': [float(g.get('eps', 0.0)) for g in optimizer.param_groups],
            # bias_correction is passed per group into adam_update and adamw_mode is baked in at
            # create_adam; neither is reconstructible from the values above, so record them.
            'bias_corrections': [g.get('bias_correction') for g in optimizer.param_groups],
            'adamw_modes': [getattr(optimizer, 'adam_w_mode', None)],
            # The wrapper does not expose adam_w_mode (None on both arms proves nothing); read it on
            # the inner DeepSpeedCPUAdam via the attribute walk, keeping the vacuous reading beside it.
            'inner_adamw_modes': [getattr(inner_opt, 'adam_w_mode', None)],
            # The fused CPU kernel gets the INNER optimizer's groups, which a rebuilt optimizer can
            # leave disagreeing with the wrapper's; record inner scalars too (weight_decay matters).
            'inner_param_groups': [{
                'lr': group.get('lr'),
                'weight_decay': group.get('weight_decay'),
                'eps': group.get('eps'),
                'betas': list(group.get('betas') or ()),
                'bias_correction': group.get('bias_correction'),
            } for group in getattr(inner_opt, 'param_groups', []) or []],
            'inner_opt_ids': [getattr(inner_opt, 'opt_id', None)],
            'inner_fp32_states': [getattr(inner_opt, 'fp32_optimizer_states', None)],
            'inner_optimizer':
            type(optimizer).__name__,
            'engine_counters':
            self.strategy.engine_counters(self.model),
            # The console rounds grad_norm to four decimals; where the engine owns the update,
            # param.grad is consumed, so the engine's full-precision norm is the only readable form.
            'engine_grad_norm':
            (self.strategy.engine_grad_norm(self.model) if self.strategy.owns_update_step() else None),
            'pre':
            pre,
            'grad':
            grad,
            'post':
            post,
            # An engine-owning strategy brackets engine.step itself; the pair computed here runs
            # after that step, so on such a tier it reads as an unchanged master over a moved step.
            'master_pre':
            engine_step.get('master_pre', master_pre or {}),
            'master_post':
            engine_step.get('master_post', master_post),
            'grad_partition_pre':
            engine_step.get('grad_partition_pre', {}),
            # The Adam moments the update is about to consume, read before it overwrites them in
            # place; they separate "restore lost them" from "the update is not reproducible".
            'optim_moment_pre':
            engine_step.get('optim_moment_pre', {}),
            # Loop-owned update: moments already overwritten, so this read is post-update and named
            # so -- post(N) is pre(N+1), tiling the same sequence.
            'optim_moment_post':
            optim_moment_post,
            # ZeRO-2 hands the CPU optimizer this step's reduced gradient inside step: the pre-step
            # partition read is the PREVIOUS gradient; the post-step read is the one consumed.
            'grad_partition_post':
            engine_step.get('grad_partition_post', {}),
            'grad_partition_layout':
            engine_step.get('layout', {}),
            # The engine's own clip inputs per unscale_and_clip_grads call (fp64, not the bf16
            # print aggregate): the last unmeasured input to the update on the engine-owned path.
            'clip_coefficients':
            engine_step.get('clip_coefficients', []),
        }
        with open(f'{prefix}.rank{rank}.jsonl', 'a') as handle:
            handle.write(json.dumps(record) + '\n')

    def _create_param_group(self,
                            adapter_name: str,
                            lr: float = DEFAULT_LEARNING_RATE,
                            weight_decay: float = DEFAULT_WEIGHT_DECAY,
                            **kwargs):
        # Some code borrowed from transformers

        def get_parameter_names(model, forbidden_layer_types, forbidden_layer_names=None):
            forbidden_layer_patterns = ([re.compile(pattern) for pattern in forbidden_layer_names]
                                        if forbidden_layer_names is not None else [])
            result = []
            for name, child in model.named_children():
                child_params = get_parameter_names(child, forbidden_layer_types, forbidden_layer_names)
                result += [
                    f'{name}.{n}' for n in child_params
                    if not isinstance(child, tuple(forbidden_layer_types)) and not any(
                        pattern.search(f'{name}.{n}'.lower()) for pattern in forbidden_layer_patterns)
                ]
            # Add model specific parameters that are not in any child
            result += [
                k for k in model._parameters
                if not any(pattern.search(k.lower()) for pattern in forbidden_layer_patterns)
            ]

            return result

        forbidden_name_patterns = [r'bias', r'layernorm', r'rmsnorm', r'(?:^|\.)norm(?:$|\.)', r'_norm(?:$|\.)']
        # Match names from the same unwrapped model used by _get_trainable_parameters.
        # DDP's module prefix otherwise changes optimizer groups for later tenants.
        decay_parameters = get_parameter_names(
            self.strategy.unwrap_model(self.model), [torch.nn.LayerNorm], forbidden_name_patterns)
        params = self._get_trainable_parameters(adapter_name)
        decay_param_names = [n for n, p in params.items() if (n in decay_parameters and p.requires_grad)]
        no_decay_param_names = [n for n, p in params.items() if (n not in decay_parameters and p.requires_grad)]
        optimizer_grouped_parameters = [
            {
                'params': [params[n] for n in decay_param_names],
                'param_names': decay_param_names,
                'weight_decay': weight_decay,
                'lr': lr
            },
            {
                'params': [params[n] for n in no_decay_param_names],
                'param_names': no_decay_param_names,
                'weight_decay': 0.0,
                'lr': lr
            },
        ]
        return optimizer_grouped_parameters

    @remote_function()
    def step(self, **kwargs):
        """Optimizer step.

        Args:
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed for `optimizer.step`.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('step the optimizer')
        grad_accum_steps = kwargs.pop('gradient_accumulation_steps', None)
        if not optimizer_config.do_grad_sync(grad_accum_steps):
            return
        optimizer = optimizer_config.optimizer
        scaler = optimizer_config.scaler
        assert isinstance(optimizer, Optimizer), 'Set optimizer correctly before forwarding'

        context = contextlib.nullcontext
        if self.device_mesh is not None and self.device_mesh.tp_world_size > 1:
            from torch.distributed.tensor.experimental import implicit_replication
            context = implicit_replication

        optim_params = kwargs.pop('optim_params', {})
        if optim_params:
            # After _lazy_wrap_model the optimizer may be wrapped (e.g.
            # accelerate's AcceleratedOptimizer); check the inner instance.
            inner_optimizer = getattr(optimizer, 'optimizer', optimizer)
            assert isinstance(inner_optimizer, (AdamW, Adam)), \
                f'optim_params is only supported for Adam/AdamW, got {type(inner_optimizer).__name__}'
            for group in optimizer.param_groups:
                group['lr'] = optim_params['lr']
                if group['weight_decay'] > 0.0 and optim_params.get('weight_decay', None) is not None:
                    group['weight_decay'] = optim_params['weight_decay']
                if optim_params.get('eps') is not None:
                    group['eps'] = optim_params['eps']
                if optim_params.get('betas') is not None:
                    group['betas'] = optim_params['betas']

        with context():
            if scaler is not None and not self.strategy.owns_update_step():
                scaler.step(optimizer, **kwargs)
                scaler.update()
                optimizer_config.scaler_has_nan = sum(v.item()
                                                      for v in scaler._found_inf_per_device(optimizer).values()) > 0
            else:
                # Under such a strategy the engine already applied the update inside backward, and
                # accelerate's DeepSpeedOptimizerWrapper.step is a documented no-op.
                optimizer.step(**kwargs)

    @remote_function()
    def zero_grad(self, **kwargs):
        """Optimizer zero_grad.

        Args:
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed for `optimizer.zero_grad`.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('zero gradients')
        if not optimizer_config.do_grad_sync(kwargs.pop('gradient_accumulation_steps', None)):
            return
        optimizer = optimizer_config.optimizer
        assert isinstance(optimizer, Optimizer), 'Set optimizer correctly before forwarding'
        optimizer.zero_grad(set_to_none=True)

    @remote_function()
    def lr_step(self, **kwargs):
        """Do lr_scheduler step.

        Args:
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed for `lr_scheduler.step`.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('step the learning-rate scheduler')
        if not optimizer_config.do_grad_sync(kwargs.pop('gradient_accumulation_steps', None)):
            return
        if optimizer_config.scaler_has_nan:
            return
        lr_scheduler = optimizer_config.lr_scheduler
        if lr_scheduler is not None:
            lr_scheduler.step(**kwargs)

    # dispatch='all', not 'slice': this is CONFIGURATION, every replica must build the same loss;
    # 'slice' would split a short list knob (e.g. DPO loss_type=['sigmoid']) across DP ranks.
    @remote_function(dispatch='all')
    @timed
    def set_loss(self, loss_cls: Union[Loss, Type[Loss], str, Callable[[InputFeature, ModelOutput, ...], torch.Tensor]],
                 **kwargs):
        """Set the loss instance.

        Args:
            loss_cls: A loss class name, a loss plugin id, or a loss class type/instance.
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the loss instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        loss_key = kwargs.pop('loss_key', None)
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.set_loss(construct_class(loss_cls, Loss, twinkle.loss, **kwargs), loss_key=loss_key)

    @remote_function(dispatch='all')
    @timed
    def set_optimizer(self, optimizer_cls: Union[Type[Optimizer], str, Optimizer], **kwargs):
        """Set the optimizer.

        Args:
            optimizer_cls: An optimizer class name, an optimizer plugin id, or an optimizer class type/instance.
                Besides `torch.optim` optimizers, the GaLore optimizers (`GaLoreAdamW`, `GaLoreAdafactor`,
                `GaLoreAdamW8bit`, `QGaLoreAdamW8bit`) and `MuonClip` in `twinkle.module.optimizer` are supported.
            **kwargs:
                adapter_name: Lora adapter name.
                lr: Learning rate
                weight_decay: Weight decay
                param_groups_spec: An ordered list of backend-neutral grouping rules (first match wins)
                    that split the decay / no-decay param groups into per-rule sub-groups with their own
                    lr / weight_decay -- e.g. per-tower learning rates or LoRA+. Matched here on the
                    worker against the real parameters (see `twinkle.module.optimizer.param_groups`), so
                    the driver only ships data. Applied before galore_config / muon_config reshaping.
                galore_config: A `GaLoreConfig` or a dict of its fields, enabling GaLore low-rank gradient
                    projection on the matched param groups. Only takes effect for the GaLore optimizers.
                muon_config: A `MuonConfig` or a dict of its fields, marking which param groups take the
                    Muon update and which are subject to QK-Clip. Only takes effect for `MuonClip`, and
                    passing it is how `MuonClip` gets more than plain momentum SGD.
                Any parameters needed to construct the optimizer instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        # Metric copies the dp group at construction, before dist init; rebuild here (first post-init
        # path on every backend) for dp-wide token-weighted logging. Logging only.
        self._ensure_optimizer_dp_groups()
        optimizer_config = self.optimizer_group[adapter_name]
        galore_config = kwargs.pop('galore_config', None)
        muon_config = kwargs.pop('muon_config', None)
        param_groups_spec = kwargs.pop('param_groups_spec', None)
        if isinstance(optimizer_cls, Optimizer):
            optimizer_config.optimizer = optimizer_cls
            return

        params = kwargs.pop('params', None)
        if params is None:
            lr = kwargs.get('lr', DEFAULT_LEARNING_RATE)
            weight_decay = kwargs.get('weight_decay', DEFAULT_WEIGHT_DECAY)
            params = self._create_param_group(adapter_name, lr=lr, weight_decay=weight_decay)
        if param_groups_spec:
            # Split decay / no-decay groups by the spec before GaLore / Muon reshape them; the match
            # runs worker-side against the real (unwrapped) parameters.
            params = apply_param_groups_spec(
                params,
                param_groups_spec,
                model=self.strategy.unwrap_model(self.model),
                tower_prefixes=resolve_tower_prefixes(self.model_arch))
        if galore_config is not None and muon_config is not None:
            raise ValueError('galore_config and muon_config are mutually exclusive: the Muon grouping '
                             'would stamp GaLore keys (rank, proj_type, ...) onto every sub-group.')
        if galore_config is not None:
            if isinstance(galore_config, dict):
                galore_config = GaLoreConfig(**galore_config)
            params = create_galore_param_groups(self.strategy.unwrap_model(self.model), params, galore_config)
        if muon_config is not None:
            if isinstance(muon_config, dict):
                muon_config = MuonConfig(**muon_config)
            # Families whose output head is not 'lm_head' (internlm2 'output', chatglm
            # 'transformer.output_layer') would otherwise take Muon; embeddings are excluded by type.
            lm_head = self.model_arch.get('lm_head')
            if lm_head and lm_head not in muon_config.exclude_keys:
                muon_config.exclude_keys = list(muon_config.exclude_keys) + [lm_head]
            params = create_muon_param_groups(params, muon_config, model=self.strategy.unwrap_model(self.model))
        if hasattr(self.strategy, 'adjust_optimizer_kwargs'):
            kwargs = self.strategy.adjust_optimizer_kwargs(optimizer_cls, kwargs)
        optimizer_config.optimizer = construct_class(
            optimizer_cls,
            Optimizer,
            [torch.optim, twinkle.module.optimizer],
            params=params,
            **kwargs,
        )

    def _get_trainable_parameters(self, adapter_name=_default_adapter_name):
        is_default = adapter_name == _default_adapter_name
        # Match raw nn.Parameter weights (EP LoRA) too; the trailing boundary keeps lora_2 from selecting
        # lora_20..29, and trainable_tokens_delta (a ParameterDict) must match or the optimizer is empty.
        pattern = re.compile(rf'\.(?:lora_\w+|modules_to_save|trainable_tokens_\w+)\.{re.escape(adapter_name)}(?:\.|$)')
        params = {}
        model = self.strategy.unwrap_model(self.model)
        for name, param in model.named_parameters():
            if param.requires_grad and (pattern.search(name) or is_default):
                params[name] = param
        # Merge the attached readout head's trainable params (resolved via head_for): module-held heads
        # never show in named_parameters; the multi-LoRA host merges its pre-allocated slots itself.
        if getattr(self, 'task_head_slots', None) is None:
            heads = getattr(model, 'task_heads', None)
            if heads is not None:
                head = heads.get(adapter_name)
            else:
                head = next((getattr(model, name)
                             for name in HEAD_MODULE_NAMES if getattr(model, name, None) is not None), None)
            if head is not None:
                known = set(map(id, params.values()))
                for name, param in head.named_parameters():
                    if param.requires_grad and id(param) not in known:
                        params[f'task_head.{name}'] = param
        return params

    @remote_function()
    @timed
    def set_lr_scheduler(self, scheduler_cls: Union[Type[LRScheduler], str, LRScheduler], **kwargs):
        """Set the lr_scheduler.

        Args:
            scheduler_cls: An lr_scheduler class name, an lr_scheduler plugin id, or an lr_scheduler class type.
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the lr_scheduler instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer = optimizer_config.optimizer
        assert isinstance(optimizer, Optimizer), 'Set optimizer correctly before setting lr_scheduler'
        kwargs['optimizer'] = optimizer
        scheduler = construct_class(scheduler_cls, LRScheduler, [torch.optim.lr_scheduler, twinkle.module.scheduler],
                                    **kwargs)
        optimizer_config.lr_scheduler = scheduler
        # The wrap may need to rebuild the scheduler on the optimizer a strategy installs (see
        # _rebind_lr_scheduler): remember the spec exactly as it was constructed.
        optimizer_config._scheduler_spec = (scheduler_cls, {
            key: value
            for key, value in kwargs.items() if key != 'optimizer'
        })

    @remote_function(dispatch='all')
    def empty_cache(self, **kwargs):
        """Release the caching allocator's unused blocks on every worker.

        dispatch='all': each rank holds its own device memory; backend-agnostic through torch_util.
        """
        torch_util.empty_cache()

    def __del__(self):
        # At interpreter shutdown the hub's globals are torn down while models are still collected;
        # wait only while the hub state is alive (genuine errors still propagate).
        wait_for = getattr(HubOperation, 'wait_for', None)
        if wait_for is not None and wait_for.__globals__.get('_futures') is not None:
            wait_for()
        # Chain to TrainableModel.__del__: an unjoined in-flight async write at teardown
        # would silently lose the checkpoint.
        super().__del__()

    # lazy_collect=False: the caller acts on the save immediately (rotation, args.json, returned path);
    # a lazy final save nothing follows would be torn down with the actor before writing.
    @remote_function(collect='first', lazy_collect=False)
    @timed
    def save_initial_adapter(self, initial_dir: str, adapter_name: Optional[str] = None) -> bool:
        """Save the adapter's *initial* (pre-training) weights as a plain-LoRA checkpoint.

        A base-modifying init (pissa / olora / corda ...) leaves the trained adapter mergeable only
        into the residual base; this snapshot is what save_converted_adapter folds against.
        False when there is nothing worth snapshotting.
        """
        model = self.strategy.unwrap_model(self.model)
        if not isinstance(model, PeftModel):
            return False
        adapter_name = adapter_name or self._get_default_group()
        config = model.peft_config.get(adapter_name)
        if not isinstance(config.init_lora_weights, str):
            return False
        init_lora_weights = config.init_lora_weights
        config.init_lora_weights = True
        try:
            with write_dir(initial_dir) as local:
                model.save_pretrained(local)
        finally:
            config.init_lora_weights = init_lora_weights
        return True

    @remote_function(collect='first', lazy_collect=False)
    @timed
    def save_converted_adapter(self,
                               converted_dir: str,
                               initial_model_dir: str,
                               adapter_name: Optional[str] = None) -> None:
        """Save a *converted* copy of the adapter: its delta re-expressed against the ORIGINAL base.

        peft's ``path_initial_model_for_weight_conversion`` folds the init factor back out using the
        initial snapshot, producing a plain LoRA that merges into any copy of the original base --
        the raw adapter of a base-modifying init instead only fits the residual base it trained on.
        """
        model = self.strategy.unwrap_model(self.model)
        if not isinstance(model, PeftModel):
            raise TypeError('save_converted_adapter requires a peft-wrapped model.')
        adapter_name = adapter_name or self._get_default_group()
        saved_config = copy(model.peft_config[adapter_name])
        # The conversion loads the initial snapshot through peft's inject_adapter, which freezes the
        # active adapter as a side effect; save + restore the requires_grad flags around it.
        requires_grad_state = {name: p.requires_grad for name, p in model.named_parameters()}
        with write_dir(converted_dir) as local:
            model.save_pretrained(
                local, path_initial_model_for_weight_conversion=os.path.abspath(to_local(initial_model_dir)))
        # peft replaces the adapter's config entry during conversion; restore the live one.
        model.peft_config[adapter_name] = saved_config
        for name, p in model.named_parameters():
            if name in requires_grad_state:
                p.requires_grad = requires_grad_state[name]

    @remote_function(collect='first', lazy_collect=False)
    @timed
    def save(self, name: Optional[str] = None, output_dir: Optional[str] = None, interval: int = 1, **kwargs):
        """Save model.

        Args:
            name: The name of checkpoint to save.
            output_dir: An output_dir to save the model.
            interval: Save each interval steps.
            **kwargs:
                adapter_name: Lora adapter name.
                save_optimizer: Whether to save optimizer state. Requires a complete gradient
                    accumulation window; pending gradients are not included in checkpoints.
                safe_serialization: Save weights with safetensors instead of torch serialization.
                max_shard_size: Maximum size of each full-model weight shard.
                save_total_limit: Maximum number of completed checkpoint directories to retain.
                async_save: Offload the staged weight/tokenizer/trainer-state file I/O to a background
                    writer (the state itself is always gathered synchronously).
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        safe_serialization = kwargs.pop('safe_serialization', True)
        max_shard_size = kwargs.pop('max_shard_size', '5GB')
        save_total_limit = kwargs.pop('save_total_limit', None)
        async_save = kwargs.pop('async_save', False)
        if async_save:
            # save_pretrained's all-rank barrier cannot run on the background writer.
            async_model = self.strategy.unwrap_model(self.model)
            dist_cfg = getattr(async_model.config, 'distributed_config', None)
            if not isinstance(async_model, PeftModel) and dist_cfg is not None and (getattr(
                    dist_cfg, 'tp_size', 1) > 1 or getattr(dist_cfg, 'fsdp_size', 1) > 1):
                raise ValueError('async_save is incompatible with a transformers-distributed full-model save: '
                                 'save_pretrained ends in an all-rank barrier that must run on the main thread. '
                                 'Remove --async_save for this checkpoint.')
        optimizer_config = self.optimizer_group[adapter_name]
        if name is None:
            name = f'checkpoint-step-{optimizer_config.cur_step}'
        if output_dir is None:
            output_dir = 'output'
        if optimizer_config.cur_step % interval != 0:
            return
        if kwargs.get('save_optimizer', False):
            self._validate_training_state_save(adapter_name)
        lease = self._open_checkpoint(
            output_dir,
            name,
            markers=('trainer_state.json', ) if kwargs.get('save_optimizer', False) else (),
            save_total_limit=save_total_limit)
        checkpoint_dir = lease.path
        with lease:
            if isinstance(self.strategy, NativeFSDPStrategy) and self.strategy.use_rank0_pretrained_broadcast():
                # Initial adapter snapshots precede the first forward. Materialize on every
                # rank before state-dict collectives: non-source ranks still hold meta tensors.
                self._lazy_wrap_model()
            model = self.strategy.unwrap_model(self.model)
            is_peft = isinstance(model, PeftModel)
            if is_peft and max_shard_size != '5GB':
                raise NotImplementedError(
                    'max_shard_size is not supported for PEFT adapter checkpoints; remove the option or save a '
                    'full-model checkpoint.')
            save_kwargs = {
                'safe_serialization': safe_serialization,
                'max_shard_size': max_shard_size,
            }
            if adapter_name == _default_adapter_name:
                # Full model save
                processed_state_dict = self.strategy.get_full_state_dict(self.model)
            else:
                processed_state_dict = self._get_adapter_state_dict_for_save(adapter_name)

            # Capture the head while all ranks participate and the tenant still owns its slot.
            head_state = self._task_head_state(adapter_name)
            is_master = Platform.is_master()
            tokenizer = self._checkpoint_processor(adapter_name) if is_master else None
            peft_config = model.peft_config[adapter_name] if is_master and is_peft else None
            # Unify the attached classification head into the adapter's modules_to_save keys so the
            # checkpoint matches a native-head adapter (local == remote); the sidecar is then redundant.
            head_adapter_keys, head_module_names = self._task_head_adapter_keys(adapter_name, head_state)
            # Those keys are base_model.model.* adapter keys, so they only belong in a PEFT checkpoint;
            # a full-model save keeps the model's own state_dict plus the task_head sidecar.
            head_rides_adapter = is_peft and bool(head_adapter_keys)
            if head_rides_adapter:
                processed_state_dict = {**processed_state_dict, **head_adapter_keys}
                if peft_config is not None:
                    peft_config = with_head_modules_to_save(peft_config, head_module_names)

            # Optimizer/scheduler/scaler/rng state goes through the strategy's save protocol (collectives),
            # so it stays synchronous; async only offloads the staged weight/tokenizer/trainer-state I/O.
            self._deferred_trainer_state_writes = []
            if kwargs.get('save_optimizer', False):
                self._save_training_state(
                    checkpoint_dir,
                    adapter_name=adapter_name,
                    consumed_train_samples=kwargs.get('consumed_train_samples', 0),
                    component_states=kwargs.get('component_states', {}),
                    defer_trainer_state=async_save,
                )

            deferred = list(self._deferred_trainer_state_writes)

            def _write_checkpoint() -> None:
                if not is_master:
                    return
                if peft_config is not None:
                    peft_config.save_pretrained(checkpoint_dir)
                    contiguous_dict = {k: v.contiguous() for k, v in processed_state_dict.items()}
                    if safe_serialization:
                        save_file(contiguous_dict, os.path.join(checkpoint_dir, 'adapter_model.safetensors'))
                    else:
                        torch.save(contiguous_dict, os.path.join(checkpoint_dir, 'adapter_model.bin'))
                else:
                    # A transformers DistributedConfig save ends in barrier_after_gathered_checkpoint_save,
                    # an all-rank collective: non-writer ranks must call save_pretrained too or rank 0
                    # waits forever. should_save_on_this_rank() still keeps the file writes on rank 0.
                    dist_cfg = getattr(model.config, 'distributed_config', None)
                    needs_all_ranks = dist_cfg is not None and (getattr(dist_cfg, 'tp_size', 1) > 1
                                                                or getattr(dist_cfg, 'fsdp_size', 1) > 1)
                    if not is_master and not needs_all_ranks:
                        return
                    model.save_pretrained(
                        checkpoint_dir, state_dict=processed_state_dict, is_main_process=is_master, **save_kwargs)
                    # save_pretrained may re-apply the model's load-time renaming, so compare with what
                    # was handed in rather than with the model: prefixed keys are not loadable elsewhere.
                    prefixed = verify_saved_checkpoint_keys(checkpoint_dir, set(processed_state_dict))
                    if prefixed:
                        logger.warning(
                            f'{checkpoint_dir} has {len(prefixed)} prefixed key(s) '
                            f'(e.g. {sorted(prefixed)[:3]}); native transformers / vLLM may fail to load it.')
                tokenizer.save_pretrained(checkpoint_dir)
                if not head_rides_adapter:
                    write_task_head_checkpoint(checkpoint_dir, head_state)
                stage_checkpoint_args(output_dir, lease)
                for write in deferred:
                    write()

            if async_save:
                # All ranks join previous saves in order and flush their own staged files.
                def _write_tail() -> None:
                    _write_checkpoint()
                    lease.flush_files()

                self.submit_async_write(_write_tail)
                self._defer_lease_seal(lease)
            else:
                lease.run(_write_checkpoint)  # rank-0 file I/O after every collective
                lease.commit()
        return lease.target

    def _get_adapter_state_dict_for_save(self, adapter_name: str) -> dict:
        """Return PEFT-normalized adapter state dict for saving."""
        # The strategy collector already gathers modules_to_save copies with their persistent buffers;
        # only the PEFT wrapper key segments remain to be stripped here.
        adapter_state = self.strategy.get_adapter_state_dict(self.model, adapter_name)
        return normalize_adapter_keys(adapter_state, adapter_name)

    def _optimizer_param_name_mapping(self, adapter_name: str, optimizer: Optimizer) -> Dict[str, str]:
        """Map runtime optimizer parameter names to checkpoint names."""
        return {}

    def _optimizer_state_transform(self, adapter_name: str,
                                   for_load: bool) -> Optional[Callable[[str, torch.Tensor], torch.Tensor]]:
        """A ``(name, tensor) -> tensor`` reshape of every per-parameter optimizer state entry,
        for parameters whose live shape differs from their checkpoint shape (``for_load=False``
        at save time, ``True`` on the checkpoint entries at load time). None when both match."""
        return None

    def _optimizer_checkpoint_kwargs(self, adapter_name: str, optimizer: Optimizer, for_load: bool) -> Dict[str, Any]:
        save_mapping = self._optimizer_param_name_mapping(adapter_name, optimizer)
        kwargs: Dict[str, Any] = {
            'param_name_mapping': {
                v: k
                for k, v in save_mapping.items()
            } if for_load else save_mapping,
        }
        transform = self._optimizer_state_transform(adapter_name, for_load)
        if transform is not None:
            kwargs['param_state_transform'] = transform
        return kwargs

    def _save_optimizer(self, output_dir, **kwargs):
        adapter_name = kwargs.pop('adapter_name', _default_adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer = optimizer_config.optimizer
        lr_scheduler = optimizer_config.lr_scheduler

        if optimizer is not None:
            optimizer_path = os.path.join(output_dir, 'optimizer.pt')
            self.strategy.save_optimizer_checkpoint(
                self.model,
                optimizer,
                optimizer_path,
                **self._optimizer_checkpoint_kwargs(adapter_name, optimizer, for_load=False),
            )
        if Platform.is_master():
            if lr_scheduler is not None:
                torch.save(lr_scheduler.state_dict(), os.path.join(output_dir, 'scheduler.pt'))

    def _validate_training_state_save(self, adapter_name):
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('save training state')
        optimizer = optimizer_config.optimizer
        # An engine-owning strategy owns the gradient lifecycle: ZeRO-offload keeps its flat grad
        # buffer non-None after a complete step, so rely on require_finalized / the window check.
        pending_gradients = (
            optimizer is not None and not self.strategy.owns_update_step()
            and any(parameter.grad is not None for group in optimizer.param_groups for parameter in group['params']))
        if optimizer_config.cur_step % optimizer_config.gradient_accumulation_steps or pending_gradients:
            raise ValueError(
                'save_optimizer=True requires a complete gradient accumulation window; '
                'finish the pending backward/optimizer steps and zero_grad before saving, or save weights only.')

    def _save_training_state(self, output_dir, **kwargs):
        adapter_name = kwargs.pop('adapter_name', _default_adapter_name)
        defer_trainer_state = kwargs.pop('defer_trainer_state', False)
        self._validate_training_state_save(adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        # Create the checkpoint dir here (not at the top of save()): the optimizer/scheduler files are
        # written before _write_weights(), and the hybrid path calls _save_training_state directly.
        os.makedirs(output_dir, exist_ok=True)
        self._save_optimizer(output_dir, adapter_name=adapter_name)

        # RNG state is per rank (each generator advanced by its own dropout draws); the barrier keeps
        # trainer_state.json from marking the checkpoint complete while a rank's RNG file is unwritten.
        rank = dist.get_rank() if dist.is_initialized() else 0
        torch.save(self._get_training_rng_state(), os.path.join(output_dir, f'rng_state_rank_{rank}.pt'))
        if dist.is_initialized():
            dist.barrier()

        if not Platform.is_master():
            return

        trainer_state = {
            'checkpoint_version': 1,
            'cur_step': optimizer_config.cur_step,
            'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
            'consumed_train_samples': kwargs.get('consumed_train_samples', 0),
            'component_states': kwargs.get('component_states', {}),
        }

        def _write_trainer_state() -> None:
            dump_trainer_state(trainer_state, os.path.join(output_dir, 'trainer_state.json'))

        # Under async_save the trainer_state.json is the resume completion marker: defer it to the
        # background write so a crash mid-write cannot leave a directory that looks complete.
        if defer_trainer_state:
            self._deferred_trainer_state_writes.append(_write_trainer_state)
        else:
            _write_trainer_state()

        if optimizer_config.scaler is not None:
            torch.save(
                {
                    'scaler_state_dict': optimizer_config.scaler.state_dict(),
                    'scaler_has_nan': optimizer_config.scaler_has_nan,
                },
                os.path.join(output_dir, 'scaler.pt'),
            )

    def _checkpoint_processor(self, adapter_name):
        template = self.optimizer_group[adapter_name].template
        return self._default_tokenizer if template is None else template.processor

    def _save_tokenizer(self, output_dir, **kwargs):
        if Platform.is_master():
            self._checkpoint_processor(kwargs.get('adapter_name', _default_adapter_name)).save_pretrained(output_dir)

    @remote_function()
    @timed
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        """Load model state and optionally optimizer state from a checkpoint.

        Args:
            name: The name of checkpoint to load.
            output_dir: An output_dir to load the model.
            **kwargs:
                adapter_name: Adapter to load.
                load_optimizer: Whether to load optimizer and scheduler states.
        """
        load_optimizer = kwargs.get('load_optimizer', False)
        # Without the optimizer, an object-store checkpoint only needs its weights / configs: skip the
        # optimizer, scheduler, RNG and DeepSpeed shard files instead of downloading them. A resume refuses an
        # incomplete checkpoint before reading anything from it.
        ignore_patterns = None if load_optimizer else _OPTIMIZER_STATE_PATTERNS
        require = ('trainer_state.json', ) if load_optimizer else ()
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())

        if output_dir is None:
            if is_remote_url(name):
                checkpoint_dir = to_local(name, require=require, ignore_patterns=ignore_patterns)
            elif os.path.exists(name):
                checkpoint_dir = name
            else:
                # load from hub
                token = kwargs.pop('token', None)
                checkpoint_dir = HubOperation.download_model(name, token=token)
        else:
            checkpoint_dir = to_local(os.path.join(output_dir, name), require=require, ignore_patterns=ignore_patterns)
        model = self.strategy.unwrap_model(self.model)
        if isinstance(model, PeftModel):
            adapter_weights = load_peft_weights(checkpoint_dir, device='cpu')
            self.strategy.load_peft_weights(model, adapter_weights, adapter_name)
        else:
            # Full-parameter model: save_pretrained writes the original key format, so replay the
            # model's load-time weight conversion before the strict in-place load.
            state_dict = _read_hf_state_dict(checkpoint_dir)
            state_dict = convert_checkpoint_keys_to_runtime(model, state_dict)
            self.strategy.load_full_state_dict(self.model, state_dict)
        # A native-head model leaves the unified keys to peft (already loaded).
        self._load_task_head(checkpoint_dir, adapter_name)

        if load_optimizer:
            self._load_optimizer(checkpoint_dir, adapter_name=adapter_name)

    @remote_function()
    def reload_initial_weights(self, **kwargs):
        """Reload the base model weights from ``self.model_id``.

        Used by full-parameter server deployments after a tenant releases the
        (exclusive) model, so the next tenant starts from clean pretrained
        weights instead of the previous tenant's trained weights.
        """
        if kwargs.get('reset_training_state', False):
            for optimizer_group in self.optimizer_group.values():
                self.unregister_mm_forward_hook(optimizer_group)
            self.optimizer_group = {_default_adapter_name: self._construct_default_optimizer_group()}
            self.optimizer_group[_default_adapter_name].adapter_name = _default_adapter_name
            self.active_group = _default_adapter_name
            if self._model_wrapped:
                self.register_mm_forward_hook(self.optimizer_group[_default_adapter_name])

        if not self.model_id:
            logger.warning('reload_initial_weights skipped: model_id is not set (blank model).')
            return
        state_dict = _read_hf_state_dict(self.model_id)
        state_dict = convert_checkpoint_keys_to_runtime(self.strategy.unwrap_model(self.model), state_dict)
        self.strategy.load_full_state_dict(self.model, state_dict)
        # Drop any leftover gradients from the previous tenant so they cannot
        # leak into the next tenant's first optimizer step.
        for param in self.model.parameters():
            param.grad = None

    def _load_optimizer(self, checkpoint_dir, **kwargs):
        adapter_name = kwargs.pop('adapter_name', _default_adapter_name)
        strict = kwargs.pop('strict', False)
        # assume optimizer and lr_scheduler are created
        optimizer_config = self.optimizer_group[adapter_name]

        optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pt')
        scheduler_path = os.path.join(checkpoint_dir, 'scheduler.pt')

        if strict and not self.strategy.optimizer_checkpoint_exists(checkpoint_dir):
            raise FileNotFoundError(
                f'{checkpoint_dir} holds no optimizer checkpoint although trainer_state.json marks a '
                'full one: resuming would silently train on with a fresh optimizer. Restore it from a '
                'healthy copy, or start a new run from the weights with the model-only load path '
                '(e.g. --resume_only_model true).')
        if strict and optimizer_config.lr_scheduler is not None and not os.path.exists(scheduler_path):
            raise FileNotFoundError(
                f'{scheduler_path} is missing although trainer_state.json marks a full checkpoint: '
                'resuming would silently apply a fresh lr schedule. Restore the file from a healthy '
                'copy, or start a new run from the weights with the model-only load path '
                '(e.g. --resume_only_model true).')

        if self.strategy.optimizer_checkpoint_exists(checkpoint_dir) and optimizer_config.optimizer is not None:
            if self.strategy.needs_wrapped_optimizer_state() and not self._model_wrapped:
                self._lazy_wrap_model()
            optimizer = optimizer_config.optimizer
            self.strategy.load_optimizer_checkpoint(
                self.model,
                optimizer,
                optimizer_path,
                **self._optimizer_checkpoint_kwargs(adapter_name, optimizer, for_load=True),
            )

        if os.path.exists(scheduler_path) and optimizer_config.lr_scheduler is not None:
            state_dict = torch.load(scheduler_path, map_location='cpu', weights_only=True)
            optimizer_config.lr_scheduler.load_state_dict(state_dict)

    @staticmethod
    def _ensure_lora_dtype(model):
        """Force LoRA parameters to use the same dtype as base model for FSDP2 compatibility."""
        base_dtype = None
        # Platforms answering aligns_param_dtype_to_base() walk all parameters for the base dtype
        # (NPU FSDP2 requires every parameter to match); elsewhere the first hit suffices.
        align_all = Platform.get_platform().aligns_param_dtype_to_base()
        for param in model.parameters():
            if base_dtype is None and param.dtype in (torch.float16, torch.bfloat16, torch.float32):
                base_dtype = param.dtype
            if base_dtype is not None and align_all:
                break
        if base_dtype is None:
            return

        with torch.no_grad():
            for name, param in model.named_parameters():
                if (align_all or 'lora_' in name.lower()) and param.dtype != base_dtype:
                    param.data = param.data.to(base_dtype)

    def _load_scaler_state(self, scaler_path, **kwargs):
        adapter_name = kwargs.pop('adapter_name', _default_adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        if optimizer_config.scaler is None:
            raise ValueError(f'Grad scaler is not configured for adapter {adapter_name!r}')

        scaler_state = torch.load(scaler_path, map_location='cpu', weights_only=True)
        optimizer_config.scaler.load_state_dict(scaler_state['scaler_state_dict'])
        optimizer_config.scaler_has_nan = scaler_state.get('scaler_has_nan', False)

    def _get_training_rng_state(self):
        # numpy's state tuple carries int64 scalars/ndarray that weights_only refuses; store the key
        # as a plain list (np.random.set_state accepts it) so the file loads with weights_only=True.
        numpy_name, numpy_key, numpy_pos, numpy_has_gauss, numpy_cached = np.random.get_state()
        state = {
            'python_rng_state': random.getstate(),
            'numpy_rng_state':
            (numpy_name, numpy_key.tolist(), int(numpy_pos), int(numpy_has_gauss), float(numpy_cached)),
            'torch_rng_state': torch.get_rng_state(),
        }

        device_prefix = Platform.device_prefix()
        device_module = getattr(torch, device_prefix, None)
        if device_module and hasattr(device_module, 'is_available') and device_module.is_available():
            state['device_type'] = device_prefix
            state['device_rng_state'] = device_module.get_rng_state()
        else:
            state['device_type'] = 'cpu'
            state['device_rng_state'] = None
        return state

    def _load_rng_state(self, rng_path):
        try:
            rng_state = torch.load(rng_path, map_location='cpu', weights_only=True)
        except Exception as error:
            raise ValueError(f'Cannot load checkpoint RNG state {rng_path} in weights-only mode.') from error
        random.setstate(rng_state['python_rng_state'])
        np.random.set_state(rng_state['numpy_rng_state'])
        torch.set_rng_state(rng_state['torch_rng_state'])

        device_type = rng_state.get('device_type')
        device_rng_state = rng_state.get('device_rng_state')
        if device_type != 'cpu' and device_rng_state is not None:
            device_module = getattr(torch, device_type, None)
            if device_module and hasattr(device_module, 'is_available') and device_module.is_available():
                device_module.set_rng_state(device_rng_state)

    def _restore_training_state(self, checkpoint_dir, *, adapter_name=''):
        checkpoint_dir = to_local(checkpoint_dir, require=('trainer_state.json', ))
        trainer_state_path = os.path.join(checkpoint_dir, 'trainer_state.json')
        trainer_state = load_trainer_state(trainer_state_path)
        if trainer_state['cur_step'] % trainer_state['gradient_accumulation_steps']:
            raise ValueError('Checkpoint was saved during gradient accumulation without pending gradients; '
                             'use resume_only_model=True to start fresh, or resume a complete accumulation window.')

        adapter_name = adapter_name or self._get_default_group()
        optimizer_config = self.optimizer_group[adapter_name]
        # A full resume promised by trainer_state.json must really restore optimizer and lr schedule;
        # strict raises on each missing piece (the lenient load() path keeps skip-if-missing).
        self._load_optimizer(checkpoint_dir, adapter_name=adapter_name, strict=True)
        scaler_path = os.path.join(checkpoint_dir, 'scaler.pt')
        if os.path.exists(scaler_path) and optimizer_config.scaler is not None:
            self._load_scaler_state(scaler_path, adapter_name=adapter_name)
        rank = dist.get_rank() if dist.is_initialized() else 0
        rng_path = os.path.join(checkpoint_dir, f'rng_state_rank_{rank}.pt')
        if os.path.exists(rng_path):
            self._load_rng_state(rng_path)
        else:
            logger.warning('Missing RNG state for rank %s. Resuming with its current random stream.', rank)
        optimizer_config.cur_step = trainer_state['cur_step']
        optimizer_config.gradient_accumulation_steps = trainer_state['gradient_accumulation_steps']

        return trainer_state

    # lazy_collect=False + sync=True: the driver consumes the returned training-state dict immediately
    # (loop.resume() subscripts state['cur_step']); a lazy handle would return an un-collected callable.
    # Restore time scales with checkpoint size and storage bandwidth, so the hang guard is configurable:
    # a 132 GiB DeepSpeed checkpoint over NFS needs ~75 min (check_ckpt_list reads it once, load again).
    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, timeout=resume_timeout_s())
    @timed
    def resume_from_checkpoint(self, checkpoint_dir, *, resume_only_model=False, **kwargs):
        adapter_name = kwargs.get('adapter_name', '')

        self.load(checkpoint_dir, adapter_name=adapter_name)

        if resume_only_model:
            optimizer_config = self.optimizer_group[adapter_name]
            return {
                'cur_step': 0,
                'consumed_train_samples': 0,
                'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
                'component_states': {},
            }

        trainer_state = self._restore_training_state(checkpoint_dir, adapter_name=adapter_name)
        from twinkle.model.base import warn_cumulative_metric_state_not_restored

        # The full-resume path must resolve its own group: optimizer_config above is bound only in
        # the resume_only_model branch. Resolve it exactly as _restore_training_state does.
        optimizer_config = self.optimizer_group[adapter_name or self._get_default_group()]
        warn_cumulative_metric_state_not_restored(optimizer_config, 'transformers')
        result = {
            'cur_step': trainer_state['cur_step'],
            'consumed_train_samples': trainer_state['consumed_train_samples'],
            'gradient_accumulation_steps': trainer_state['gradient_accumulation_steps'],
        }
        if 'component_states' in trainer_state:
            result['component_states'] = trainer_state['component_states']
        return result

    @remote_function(collect='first')
    def get_state_dict(self, **kwargs):
        return self._get_trainable_parameters(kwargs.pop('adapter_name', self._get_default_group()))

    @remote_function(collect='first', lazy_collect=False)
    def get_peft_config_dict(self, adapter_name: str = None) -> dict:
        """Return the PEFT config as a dict for vLLM's PEFTHelper.

        Used by CheckpointEngineManager to pass peft_config to the sampler
        when doing LoRA-only weight sync.

        Returns:
            PEFT config dict, or None if the model has no LoRA adapter.
        """
        if adapter_name is None:
            adapter_name = self._get_default_group()
        optimizer_config = self.optimizer_group.get(adapter_name)
        if optimizer_config is None or optimizer_config.adapter_config is None:
            return None
        config = optimizer_config.adapter_config
        # PeftConfig can be a dict-like mapping (e.g. {adapter_name: LoraConfig})
        # or a single LoraConfig.  Normalize to a single config.
        if isinstance(config, dict):
            config = config.get(adapter_name, next(iter(config.values())))
        _peft_config = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
        # PEFT itself declares stacked-parameter targets through target_parameters, which is the fused
        # (3D) MoE form, so the sampler can forward the tensors without inspecting any key.
        _peft_config['moe_lora_fused'] = bool(getattr(config, 'target_parameters', None))
        return _peft_config

    @remote_function(collect='first', lazy_collect=False)
    @timed
    def calculate_metric(self, is_training, **kwargs):
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('calculate metrics')
        return optimizer_config.calculate_metrics(is_training)

    def _patch_adapter(self, adapter_name: str, config_or_dir: Union[PeftConfig, str], **kwargs):
        assert adapter_name, 'Use a different adapter_name, current is empty.'
        freeze_llm = kwargs.pop('freeze_llm', False)
        freeze_vit = kwargs.pop('freeze_vit', True)
        freeze_aligner = kwargs.pop('freeze_aligner', True)
        unwrapped_model = self.strategy.unwrap_model(self.model)
        is_multimodal = bool(self.model_arch.get('vision_tower') or self.model_arch.get('aligner'))
        if not isinstance(config_or_dir, str):
            # Resolve a multimodal ``all-linear`` first: prepare_adapter_config replaces the sentinel
            # with an explicit name list on peft < 0.22, and the narrowing only recognizes the
            # sentinel. A dense model's ``all-linear`` is resolved after expert parallel, below.
            if is_multimodal:
                from twinkle.model.transformers.target_modules import narrow_multimodal_all_linear
                narrow_multimodal_all_linear(
                    unwrapped_model,
                    config_or_dir,
                    self.model_arch,
                    freeze_llm=freeze_llm,
                    freeze_vit=freeze_vit,
                    freeze_aligner=freeze_aligner)
            config_or_dir = self.strategy.prepare_adapter_config(config_or_dir, unwrapped_model)

        if getattr(self, '_enable_expert_parallel', False):
            self.strategy.capture_pre_ep_state_if_needed(self.model, enable_ep=self._enable_expert_parallel)
            self._maybe_apply_expert_parallel()
            unwrapped_model = self.strategy.unwrap_model(self.model)

        task_head_loader = kwargs.pop('task_head_loader', None)
        task = kwargs.pop('task', None)
        num_labels = kwargs.pop('num_labels', None)
        # A seq_cls / reranker model that builds its own classification head keeps it in
        # modules_to_save; only a headless one gets an attached readout head in its place.
        headless = task in ('seq_cls', 'reranker') and not has_native_classification_head(unwrapped_model)
        attach_head = (task_head_loader is not None or task is not None) and (headless
                                                                              or task not in ('seq_cls', 'reranker'))

        if isinstance(config_or_dir, str):
            config_or_dir = HubOperation.download_model(config_or_dir)
            _adapted_model = PeftModel.from_pretrained(
                unwrapped_model,
                model_id=config_or_dir,
                adapter_name=adapter_name,
                is_trainable=kwargs.get('is_trainable', True))
            if unwrapped_model is self.model:
                self.model = _adapted_model
            else:
                # post check: unwrapped_model must be already a peft model before wrapping ddp
                assert isinstance(unwrapped_model, PeftModel)
            # ``peft_config`` is a {adapter_name: PeftConfig} mapping; keep only this adapter's entry so
            # ``OptimizerGroup.adapter_config`` is always a single PeftConfig.
            peft_configs = _adapted_model.peft_config
            config = peft_configs.get(adapter_name, None) or next(iter(peft_configs.values()))
        else:
            config = config_or_dir
            # Expert parallel has rewritten the experts by now, which is what decides whether PEFT's
            # native ``all-linear`` can adapt every linear of a dense model.
            if not is_multimodal:
                from twinkle.model.transformers.target_modules import expand_dense_all_linear
                expand_dense_all_linear(unwrapped_model, config, self.model_arch)
            self._expand_modules_to_save(config, unwrapped_model)
            if headless:
                # An attached head is not a native module: peft's suffix match would wrap it under
                # ``task_head.classifier`` and then call a ``from_pretrained`` it does not have.
                from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES

                kept = [name for name in (config.modules_to_save or []) if name not in NATIVE_HEAD_MODULE_NAMES]
                config.modules_to_save = kept or None
            if not isinstance(unwrapped_model, PeftModel):
                assert unwrapped_model is self.model, 'Cannot wrap model with peft after DDP/FSDP!'
                self.model = get_peft_model(unwrapped_model, config, adapter_name=adapter_name)
            else:
                unwrapped_model.add_adapter(adapter_name, config)

        self._ensure_lora_dtype(self.model)
        self.optimizer_group[adapter_name] = self._construct_default_optimizer_group()
        self.optimizer_group[adapter_name].adapter_name = adapter_name
        self.optimizer_group[adapter_name].adapter_config = config
        _gas_default = kwargs.get('gradient_accumulation_steps', 1)
        self.optimizer_group[adapter_name].gradient_accumulation_steps = _gas_default
        self._patch_frozen_towers(self.model)
        self._refresh_vit_gradient_checkpointing()
        # Per-adapter readout head: decision families ship the loader's (module, class) NAME (a built
        # module cannot cross Ray); the FIRST head also lands on the single task_head/scoring_head names.
        if attach_head:
            self._add_task_head(adapter_name, task or 'decision', task_head_loader, num_labels)
            if isinstance(config_or_dir, str):
                # A checkpoint directory may carry the trained head: restore it now, so adding the
                # adapter from a directory is complete without a second load.
                self._load_task_head(config_or_dir, adapter_name)
        # peft's mark-only-adapters sweep froze a head attached before the wrap; re-activation rules
        # live on the task's spec (a no-op for models without that task's component).
        get_task_spec_obj(task or 'decision').reactivate(self.model)
        self._default_tokenizer = self.optimizer_group[adapter_name].template.processor
        self.active_group = adapter_name

    def _head_model_path(self) -> str:
        """Where the decision families' loader replays its build from."""
        return self.model_id

    def _task_head_host(self):
        """The module the heads hang on: the unwrapped model -- the same object
        ``head_for`` resolves heads on at forward time."""
        return self.strategy.unwrap_model(self.model)

    def _params_read_scope(self, params):
        return self.strategy.params_for_read(self.model, params)

    def _task_head_is_master(self) -> bool:
        return Platform.is_master()

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def save_scoring_head_sidecar(self, checkpoint_dir: str, save_weights: bool = True) -> bool:
        """Persist the attached decision scoring head beside a checkpoint, worker-side.

        The driver's Ray proxy has no ``_modules`` tree, so head discovery, save_pretrained AND the
        write lease run here (a driver-side lease stages on the wrong machine and the upload finds
        nothing). Only the master rank writes. Returns whether this rank found a head to write.
        """
        if not self._task_head_is_master():
            return False
        host = self._task_head_host()
        head = None
        for name, module in host.named_modules():
            if name in ('scoring_head', 'task_head') or name.endswith(('.scoring_head', '.task_head')):
                head = module
                break
        if head is None:
            return False
        from twinkle.utils.storage import write_dir

        with write_dir(checkpoint_dir) as local:
            head.save_pretrained(local, save_weights=save_weights)
        return True

    def _add_task_head(self, adapter_name: str, task, task_head_loader=None, num_labels=None) -> None:
        """Build one task head worker-side and register it per adapter.

        The dictionary lives on the UNWRAPPED model (the object ``head_for`` reads at forward time).
        The FIRST head also lands on the single task_head / scoring_head names; later adapters only
        enter the dictionary. A head a loader already attached (the decision families, named by
        ``task_head_loader``) IS the first adapter's head: it is registered, not rebuilt over -- a
        rebuild would drop the trained weights that loader overlaid.
        """
        if self._model_wrapped:
            # Reducers discover parameters once at wrap time; a head attached afterwards sits outside
            # DDP/FSDP gradient sync (multi-LoRA hosts pre-allocate slots before the wrap).
            raise RuntimeError('cannot attach a task head after the model is wrapped; call '
                               'add_adapter_to_model(task=...) before the first forward / save / '
                               'set_optimizer.')
        unwrapped_model = self.strategy.unwrap_model(self.model)
        spec = get_task_spec_obj(task)
        heads = getattr(unwrapped_model, 'task_heads', None)
        if heads is not None:
            heads[adapter_name] = spec.align_head(unwrapped_model,
                                                  self._build_task_head(task, task_head_loader, num_labels))
        else:
            # Only a loader-attached head is this task's; a head from another task must not be adopted.
            head = getattr(unwrapped_model, HEAD_MODULE_NAMES[0], None) if task_head_loader is not None else None
            if head is None:
                head = self._build_task_head(task, task_head_loader, num_labels)
                spec.attach_transformers(unwrapped_model, head)  # aligns internally + dual names
            unwrapped_model.task_heads = {adapter_name: spec.align_head(unwrapped_model, head)}
        # The head is attached before the lazy device wrap, when the backbone may still be on CPU;
        # align_head follows the (CPU) reference weight, and a strategy wrap that places only the
        # sharded/dispatched backbone leaves this attached head on CPU -> forward device mismatch.
        # Place it on the training device explicitly (mirrors place_megatron_head).
        from twinkle import Platform
        local_device = torch.device(Platform.get_local_device())
        placed_head = unwrapped_model.task_heads[adapter_name].to(local_device)
        unwrapped_model.task_heads[adapter_name] = placed_head
        for name in HEAD_MODULE_NAMES:
            if getattr(unwrapped_model, name, None) is not None:
                setattr(unwrapped_model, name, placed_head)

    def _tower_prefixes(self):
        """Tower roles in HF parameter-name space: the threaded ``model_arch`` plus the generator.

        Consumed by ``freeze_parameters(freeze_towers=...)``; the generator (a non-LM-head output
        decoder) is always frozen on a full run.
        """
        prefixes = resolve_tower_prefixes(self.model_arch)
        prefixes['generator'] = list(self.model_arch.get('generator') or [])
        return prefixes

    def _patch_frozen_towers(self, model) -> None:
        """Run a fully frozen vision tower without autograd."""
        prefixes = list(self.model_arch.get('vision_tower') or [])
        if not prefixes:
            return
        from twinkle.model.transformers.frozen_tower import patch_frozen_module
        from twinkle.utils import deep_getattr

        base_model = model
        while isinstance(base_model, PeftModel):
            base_model = base_model.get_base_model()
        amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(self.mixed_precision)
        for prefix in prefixes:
            tower = deep_getattr(base_model, prefix)
            if isinstance(tower, torch.nn.Module) and not any(p.requires_grad for p in tower.parameters()):
                patch_frozen_module(tower, amp_dtype=amp_dtype)

    def _expand_modules_to_save(self, config, model) -> None:
        from twinkle.model.transformers.target_modules import expand_modules_to_save
        expand_modules_to_save(model, config)

    @remote_function()
    @timed
    def add_adapter_to_model(self, adapter_name: str, config_or_dir: Union[PeftConfig, str], **kwargs):
        """Add adapter to model.

        Args:
            adapter_name: The lora adapter name.
            config_or_dir:  The lora adapter config.
            **kwargs:
                is_trainable: Whether the adapter is trainable.
                gradient_accumulation_steps: The number of gradient accumulation steps
        """
        self._patch_adapter(adapter_name, config_or_dir, **kwargs)
        # New adapter modules may be created in training mode; invalidate the frozen-actor shortcut.
        self._eval_mode = False

    @remote_function()
    @timed
    def set_template(self, template_cls: Union[Type[Template], str, Template], **kwargs):
        """Set template. This is optional, if you need to input `Trajectory`,
            you need to set the template to encode them.

        Args:
            template_cls: A template_cls class name, a template_cls plugin id, or a template_cls class type/instance.
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the template_cls instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.template = construct_template(template_cls, _default_model_id=self.tokenizer_id, **kwargs)

    @remote_function()
    @timed
    def set_processor(self, processor_cls: Union[Type[InputProcessor], str, InputProcessor, Callable], **kwargs):
        """Set task processor to prepare the task inputs.
        Args:
            processor_cls: A processor_cls class name, a processor_cls plugin id,
                or a processor_cls class type/instance.
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the processor_cls instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        kwargs['device_mesh'] = self.device_mesh
        processor = construct_class(processor_cls, InputProcessor, twinkle.processor, **kwargs)
        optimizer_config.processor = processor

    @remote_function()
    def set_grad_scaler(self, **kwargs):
        """Set the grad scaler.
        Args:
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the GradScaler instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        from torch.amp.grad_scaler import GradScaler
        grad_scaler_config = self.grad_scaler_config.copy()
        grad_scaler_config.update(kwargs)
        optimizer_config.scaler = GradScaler(**grad_scaler_config)

    @remote_function()
    @timed
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs):
        """Add an eval metric

        Args:
            metric_cls: A metric class type or id.
            is_training: Whether the metric is for training. If None, it will be used for both training and evaluation.
            **kwargs:
                adapter_name: Lora adapter name.
                Any parameters needed to construct the metric_cls instance.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        loss_key = kwargs.pop('loss_key', None)
        optimizer_config = self.optimizer_group[adapter_name]
        kwargs['device_mesh'] = self.device_mesh
        kwargs['process_group'] = optimizer_config._dp_group
        if is_training is None or is_training is True:
            metric = construct_class(metric_cls, Metric, twinkle.metric, **kwargs)
            metric._twinkle_loss_key = loss_key
            optimizer_config.train_status.metrics.append(metric)
        if not is_training:
            metric = construct_class(metric_cls, Metric, twinkle.metric, **kwargs)
            metric._twinkle_loss_key = loss_key
            optimizer_config.eval_status.metrics.append(metric)

    def _get_nb_trainable_parameters(self, adapter_name, model):
        # PEFT counts param.numel() (the DTensor's logical shape); EP slices the Parameter BEFORE
        # FSDP wraps it, so an _ep_patched experts subtree is undercounted by ep_size -- compensate.
        strategy = getattr(self, 'strategy', None)
        ep_mesh = getattr(strategy, 'ep_fsdp_device_mesh', None) if strategy is not None else None
        ep_size = ep_mesh['ep'].size() if ep_mesh is not None else 1

        ep_param_ids: set = set()
        if ep_size > 1:
            for module in model.modules():
                if not getattr(module, '_ep_patched', False):
                    continue
                experts = getattr(module, 'experts', None)
                if experts is None:
                    continue
                for p in experts.parameters():
                    ep_param_ids.add(id(p))

        trainable = 0
        total = 0
        for _, p in model.named_parameters():
            n = p.numel()
            if n == 0 and hasattr(p, 'ds_numel'):
                n = p.ds_numel
            if id(p) in ep_param_ids:
                n *= ep_size
            total += n
            if p.requires_grad:
                trainable += n
        return trainable, total

    def _get_trainable_parameters_example(self, adapter_name, model):
        trainable_param_names = []
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                trainable_param_names.append(name)
        trainable_param_names = trainable_param_names[:5] + ['...'] + trainable_param_names[-5:]
        trainable_param_names = '\n'.join(trainable_param_names)
        return trainable_param_names

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def get_train_configs(self, **kwargs) -> str:
        expr = ''
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        # adapter_config is always a single PeftConfig (see _patch_adapter); to_dict covers both
        # the from-scratch and the from-checkpoint load paths.
        if optimizer_config.adapter_config is not None:
            config = optimizer_config.adapter_config
            config = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
        else:
            config = {}
        config = {key: str(value) for key, value in config.items() if value is not None}
        trainable_params, all_param = self._get_nb_trainable_parameters(adapter_name, self.model)
        trainable_param_names = self._get_trainable_parameters_example(adapter_name, self.model)
        if optimizer_config.optimizer is not None:
            expr += (f'Adapter config:\n'
                     f'{json.dumps(config, indent=2, ensure_ascii=False)}\n'
                     f'Trainable parameters examples:\n'
                     f'{trainable_param_names}\n'
                     f'Trainable params: {trainable_params:,d} || all params: {all_param:,d} || '
                     f'trainable%: {100 * trainable_params / all_param:.4f}\n'
                     f'Optimizer: {optimizer_config.optimizer.__class__.__name__}\n'
                     f'Learning rate: {optimizer_config.optimizer.defaults.get("lr", "No default lr")}\n'
                     f'Lr scheduler: {optimizer_config.lr_scheduler.__class__.__name__}\n'
                     f'Gradient accumulation steps: {optimizer_config.gradient_accumulation_steps}\n')
        else:
            expr += (f'Adapter config:\n'
                     f'{json.dumps(config, indent=2, ensure_ascii=False)}\n'
                     f'Trainable parameters examples:\n'
                     f'{trainable_param_names}\n'
                     f'Trainable params: {trainable_params:,d} || all params: {all_param:,d} || '
                     f'trainable%: {100 * trainable_params / all_param:.4f}%\n')
        return expr

    # =========================================================================
    # Checkpoint Engine weight sync (from CheckpointEngineMixin)
    # =========================================================================
    # prepare_checkpoint_engine / init_checkpoint_process_group / finalize_checkpoint_engine are
    # inherited from CheckpointEngineMixin; the weight generator is shared by both sync paths.

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def prepare_for_lending(self) -> None:
        """Merge FSDP adapters before their shards leave the accelerator for device lending."""
        if not isinstance(self.strategy, NativeFSDPStrategy) or getattr(self, '_lent_merged_model', None) is not None:
            return
        self._lazy_wrap_model()
        model = self.strategy.unwrap_model(self.model)
        if isinstance(model, PeftModel):
            # Record ownership before merging so a partially failed merge can be undone
            # on every rank by the lending controller's rollback.
            self._lent_merged_model = model
            # Same placement rule as the export path: the merged delta must carry the base's placement.
            with lora_merge_placements(model):
                model.merge_adapter()

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def restore_after_lending(self) -> None:
        """Unmerge only after the trainer's shards are back on their original device."""
        model = getattr(self, '_lent_merged_model', None)
        if model is not None:
            with lora_merge_placements(model):
                model.unmerge_adapter()
            self._lent_merged_model = None

    def _get_weight_generator(
        self,
        adapter_name: str = None,
        base_sync_done: bool = False,
        merge_and_sync: bool = False,
        model_keys: List[str] = None,
        **kwargs,
    ):
        # Initial publication can precede the first forward (GRPO syncs weights before any training
        # step), so the loader's preparation must run here: it pins the frozen PLE n-gram table on
        # host CPU and establishes requires_grad/placement before the export reads state_dict.
        # Wrapping stays lazy, as in save(): only the rank0 broadcast build materializes here,
        # because its non-source ranks hold meta tensors until the wrap.
        self._prepare_model_for_training()
        if isinstance(self.strategy, NativeFSDPStrategy) and self.strategy.use_rank0_pretrained_broadcast():
            self._lazy_wrap_model()
        if adapter_name is None:
            adapter_name = self._get_default_group()
        # Get state dict from unwrapped model. Key shaping (PEFT segment stripping,
        # vLLM base_layer renaming) lives in twinkle.checkpoint_engine.weight_keys.
        model = self.strategy.unwrap_model(self.model)

        def _checkpoint_tensor(tensor):
            # Stage a (possibly CPU-offloaded) DTensor or host tensor onto the device before the
            # full_tensor all-gather.
            from torch.distributed.tensor import DTensor
            if isinstance(tensor, DTensor):
                tensor = tensor.to(Torch.get_device(None), non_blocking=True)
            elif tensor.device.type == 'cpu':
                tensor = tensor.to(Torch.get_device(None))
            # A keep_vars state dict hands over the live parameters; publish them detached, as state_dict() does.
            return Torch.to_local_tensor(tensor).detach()

        def _local_tied_names() -> set:
            return _tied_duplicate_names(getattr(self, 'hf_config', None), model)

        # ZeRO-3 shards would read empty: params_for_read gathers what the publication reads.
        # Pass the PREPARED model (the strategy resolves the engine by walking .module).
        lora_only = bool(adapter_name) and base_sync_done and not merge_and_sync
        published = None
        if lora_only:
            # The read scope is what this publication reads, not a name guess: peft filters the
            # state dict it is handed and returns those entries, so handing it the live parameters
            # makes the published entries the parameter objects themselves. They are read after
            # params_for_read gathered them, so this one call serves both the scope and the export.
            from peft.utils import get_peft_model_state_dict
            published = get_peft_model_state_dict(
                model, state_dict=model.state_dict(keep_vars=True), adapter_name=adapter_name)
            if not published:
                raise ValueError(f'peft returned no adapter state for {adapter_name!r}; a LoRA-only weight sync '
                                 'would publish nothing.')
            live = {id(param): param for _, param in model.named_parameters()}
            read_params = list({id(value): live[id(value)]
                                for value in published.values() if id(value) in live}.values())
            # Only these are read, so only these come back from an offload: the training loop can then
            # leave the base on the host instead of sharing the device with the sampler's weights.
            self.strategy.reload_params(self.model, read_params)
        else:
            read_params = list(model.parameters())

        def weight_generator():
            _tied_duplicates = _local_tied_names()

            def _publish(state_dict):
                # The one key-shaping exit for every full-model publication: runtime names go back to
                # checkpoint keys, adapter and duplicate tied tensors are dropped, PEFT segments stripped.
                names = []
                for name, tensor in convert_weight_keys(state_dict, model).items():
                    if is_lora_key(name) or is_trainable_tokens_key(name) or name in _tied_duplicates:
                        continue
                    tensor = _checkpoint_tensor(tensor)
                    name = normalize_param_name(name, keep_base_layer=False)
                    if not merge_and_sync:
                        # With enable_lora, name the frozen original of a LoRA-wrapped module the
                        # way vLLM addresses it; a merged or plain base gets canonical names.
                        name = add_base_layer_suffix(name, model_keys)
                    names.append(name)
                    yield name, tensor
                print_weight_example(names)

            # A merged publication must fold the adapter in on EVERY call; base_sync_done only
            # distinguishes base from adapter in the LoRA-only protocol.
            merged_peft = merge_and_sync and isinstance(model, PeftModel)
            if adapter_name and (base_sync_done or merged_peft):
                with self.strategy.params_for_read(self.model, read_params):
                    if merge_and_sync:
                        # LoRA training + full-model sync: merge, then publish the merged base.
                        def buckets():
                            merge_here = isinstance(model, PeftModel) and getattr(self, '_lent_merged_model',
                                                                                  None) is not model
                            with lora_merge_placements(model) if merge_here else contextlib.nullcontext():
                                try:
                                    if merge_here:
                                        model.merge_adapter()
                                    yield from _publish(model.state_dict())
                                finally:
                                    # A borrowed-device publication stays merged on CPU until reclaim.
                                    # Ordinary exports still own their temporary merge/unmerge pair.
                                    if merge_here:
                                        model.unmerge_adapter()

                        yield from buckets()
                    else:
                        # LoRA-only mode: send only adapter weights. ``published`` was resolved before
                        # the read scope, so its entries are the parameters that scope gathered.
                        def buckets():
                            names = []
                            for name, tensor in published.items():
                                tensor = _checkpoint_tensor(tensor)
                                if tensor.numel() == 0:
                                    # An entry peft built instead of taking from the state dict lies
                                    # outside the read scope, so it is still a shard placeholder.
                                    raise RuntimeError(
                                        f'{name} was published empty: it is outside the read scope this '
                                        'publication gathered, so it is still a shard placeholder. Sync the '
                                        'base once with merge_and_sync instead.')
                                name = normalize_param_name(name, keep_base_layer=True)
                                names.append(name)
                                yield name, tensor
                            print_weight_example(names)

                        yield from buckets()

            else:
                # Base sync of a model without a merged adapter (full-parameter training, or
                # enable_lora): the bare base goes through the same publication as a merged one.
                chunk_bytes = self.strategy.read_chunk_bytes()
                if not chunk_bytes:
                    yield from _publish(model.state_dict())
                else:
                    # keep_vars hands over the parameters themselves, so one scope gathers exactly
                    # what its chunk publishes and the rest stays partitioned.
                    state_dict = model.state_dict(keep_vars=True)
                    for chunk in revert_weight_chunks(model, state_dict, chunk_bytes):
                        with self.strategy.params_for_read(self.model, list(chunk.values())):
                            yield from _publish(chunk)

        return weight_generator()

    # ── Paired EMA support (policy→reference via checkpoint-engine) ─────────
    # send_weights / prepare_ema_sender / receive_weights_ema are inherited; the hooks below feed them.

    def _get_local_weight_generator(self):
        """Yield (name, full_tensor) for the paired-EMA stream, without HF conversion.

        Used by paired EMA: the receiver slices each tensor to its own placement
        (``blend_ema``), so the same names and shapes serve every shard layout.
        """
        model = self.strategy.unwrap_model(self.model)
        if isinstance(model, PeftModel):
            yield from self._local_adapter_merged_generator(model)
            return
        for name, tensor in self._local_bare_generator(model):
            yield name, Torch.to_local_tensor(tensor)

    def _local_bare_generator(self, model):
        """A plain policy's local state in the reference's key space: everything but the tied head.

        A bare model stores a tied ``lm_head`` and the embedding in one tensor; yielding both
        blends that storage twice on the receiver (its traversal reaches the embedding first).
        """
        tied = _tied_duplicate_names(getattr(self, 'hf_config', None), model)
        for name, tensor in model.state_dict().items():
            if name not in tied:
                yield name, tensor

    def _local_adapter_merged_generator(self, model):
        """The PEFT policy's local state in the REFERENCE's key space, adapters folded into the base weights.

        The bare reference carries canonical names and no adapter tensors, so fold every adapter
        (LoRA: ``base + scaling * B @ A``; trainable_tokens: the ``token_indices`` rows REPLACED by
        the delta, not additive) and yield canonical names. Both EMA paths read this.

        The LoRA merge runs in the parameter's own tensor space (a DTensor base keeps its sharding;
        only lora_A is all-gathered). trainable_tokens gathers the base first. Out-of-place: the
        live policy parameters must stay unmerged for continued training.
        """
        import torch
        tied = _tied_duplicate_names(getattr(self, 'hf_config', None), model)
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                if is_lora_key(name) or is_trainable_tokens_key(name) or name in tied:
                    continue
                if name.endswith('.base_layer.weight'):
                    module = model.get_submodule(name[:-len('.base_layer.weight')])
                    # A tuner layer owns ONE of the two adapters: TrainableTokensLayer has no lora_A, a
                    # LoraLayer has no trainable_tokens_delta.
                    lora_a = getattr(module, 'lora_A', None)
                    if lora_a:
                        for adapter in lora_a:
                            tensor = tensor + (module.lora_B[adapter].weight
                                               @ module.lora_A[adapter].weight) * module.scaling[adapter]
                    deltas = getattr(module, 'trainable_tokens_delta', None)
                    if deltas is not None and len(deltas):
                        if hasattr(tensor, 'full_tensor'):
                            tensor = tensor.full_tensor()
                        for adapter, delta in deltas.items():
                            # PEFT 0.20 stores token_indices as a plain list[int]; mirror PEFT's own
                            # merge (torch.tensor(...).to(device)) instead of calling .to on it.
                            index = module.token_indices[adapter]
                            if not isinstance(index, torch.Tensor):
                                index = torch.tensor(index)
                            # index_copy is dtype-strict: cast the DELTA to the base weight's
                            # dtype+device (as PEFT's merge does); upcasting the base changes the wire dtype.
                            tensor = tensor.index_copy(0, index.to(tensor.device), delta.to(tensor))
                yield normalize_param_name(name, keep_base_layer=False), Torch.to_local_tensor(tensor)

    def _get_local_state_dict(self):
        """Return {name: tensor} of this rank's LIVE local state (EMA receiver and naive sync).

        The values are ``state_dict()`` views of the parameters themselves: blending into them
        updates the model, whereas a gathered copy would leave a sharded reference untouched.
        """
        model = self.strategy.unwrap_model(self.model)
        return dict(model.state_dict())

    def _get_local_ema_source_state(self):
        """The in-process EMA source: a PEFT policy read in the reference's key space.

        The bare reference blends by canonical names, so a PEFT policy is read through the merged
        generator; a plain policy has nothing to fold.
        """
        model = self.strategy.unwrap_model(self.model)
        if isinstance(model, PeftModel):
            return dict(self._local_adapter_merged_generator(model))
        return dict(self._local_bare_generator(model))

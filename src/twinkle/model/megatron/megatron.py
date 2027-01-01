# Copyright (c) ModelScope Contributors. All rights reserved.
import contextlib
import inspect
import json
import numpy as np
import os
import random
import re
import shutil
import torch
import torch.distributed as dist
import torch.nn as nn
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import PretrainedConfig
from typing import Any, Callable, Dict, Generator, List, Literal, Optional, Tuple, Type, Union

import twinkle
import twinkle.metric
import twinkle.patch
from twinkle import DeviceMesh, Platform, remote_class, remote_function, requires, torch_util
from twinkle.checkpoint_engine.delta.trainer.backends import MegatronDeltaBackend
from twinkle.checkpoint_engine.delta.trainer.mixin import DeltaTrainerMixin
from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
from twinkle.checkpoint_engine.weight_keys import (add_base_layer_suffix, is_lora_key, normalize_param_name,
                                                   print_weight_example)
from twinkle.data_format import InputFeature, ModelOutput, Trajectory, is_encoded
from twinkle.hub import HubOperation
from twinkle.loss import CrossEntropyLoss, Loss
from twinkle.metric import LossMetric, Metric, TrainMetric
from twinkle.model.base import (ModelLoaderProtocol, TrainableModel, set_vision_tower_checkpointing,
                                stage_checkpoint_args, with_head_modules_to_save)
from twinkle.model.megatron.lora_export import hf_export_kwargs, prune_frozen_sharded_entries
from twinkle.model.micro_batch import (MicroBatchConfig, agree_micro_batch_count, equalize_packed_micro_batch_plan,
                                       global_loss_normalizer, plan_micro_batches_contiguous,
                                       sample_mean_micro_batch_scales, sequence_length, slice_loss_kwargs)
from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
from twinkle.model.state_dict_utils import merged_lora_adapters
from twinkle.model.tasks import _generative_reranker_score, get_task_spec_obj
from twinkle.patch import apply_patch
from twinkle.patch.megatron_peft import peft_config_snapshot
from twinkle.perf import timed
from twinkle.processor import InputProcessor, is_precollated
from twinkle.processor.tasks import get_task_spec
from twinkle.template import Template
from twinkle.template.utils import construct_template
from twinkle.utils import (construct_class, get_logger, pad_and_stack_tensors, seed_from_env, selective_log_softmax,
                           token_logps_from_logits)
from twinkle.utils.ipc import materialize_transport_kwargs
from twinkle.utils.storage import WriteLease, is_remote_url, to_local
from twinkle.utils.trainer_state import dump_trainer_state, load_trainer_state, resume_timeout_s
from twinkle.utils.transformers_utils import unwrap_tokenizer
from twinkle.utils.vocab_parallel import vocab_parallel_context
from .moe.router_replay import RouterReplay
from .mtp.mtp import MtpTrainingState
from .strategy import MegatronStrategy
from .utils._mindspeed_runtime import ensure_mindspeed_adaptor_patched, finalize_megatron_npu_patches
from .utils.utils import _find_embedding, _find_layers

logger = get_logger()


def _first_optimizer_lr(optimizer) -> float:
    """The learning rate of any megatron optimizer: a ChainedOptimizer fans out per model chunk."""
    chained = getattr(optimizer, 'chained_optimizers', None) or [optimizer]
    return chained[0].config.lr


def _align_distributed_optimizer_param_order(optimizer) -> None:
    """Match checkpoint indices to MCore's FP32-first main-parameter order.

    Some MCore versions index mixed groups in gradient-buffer order, then put
    FP32 parameters before low-precision master parameters in the inner optimizer.
    A decision head kept in FP32 exposes this mismatch during checkpoint save/load.
    """
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    for part in getattr(optimizer, 'chained_optimizers', None) or [optimizer]:
        if not isinstance(part, DistributedOptimizer):
            continue
        fp32_groups = getattr(part, 'model_fp32_groups', ())
        low_groups = getattr(part, 'model_float16_groups', ())
        for group_index, (fp32, low) in enumerate(zip(fp32_groups, low_groups, strict=True)):
            if fp32 and low:
                for param_index, param in enumerate([*fp32, *low]):
                    part.model_param_group_index_map[param] = (group_index, param_index)


def _gather_vocab_parallel(tensor):
    """Differentiable vocab all-gather: ``[n, V/TP]`` -> ``[n, V]`` (identity when TP=1).

    Used by the decision readout to hand a head full-vocab logits at its readout positions:
    the verbalizer heads log-softmax over the WHOLE vocab (a column subset would change the
    normalization), and the backward must flow back into this rank's vocab shard.
    """
    from megatron.core import mpu
    if mpu.get_tensor_model_parallel_world_size() <= 1:
        return tensor
    from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
    return gather_from_tensor_model_parallel_region(tensor)


#: Multimodal-only rollout payload (token-type markers + media planes); a text-only GPTModel's
#: forward cannot consume them, so they are projected out before model(**kwargs).
_MM_ONLY_FIELDS = frozenset({
    'mm_token_type_ids',
    'second_per_grid_ts',
    'pixel_values',
    'image_grid_thw',
    'pixel_values_videos',
    'video_grid_thw',
    'input_features',
    'input_features_mask',
    'feature_attention_mask',
    'grid_thws',
})


@lru_cache(maxsize=128)
def _backbone_forward_interface(forward_func):
    """(has_var_keyword, named_params) of a backbone's forward -- its modality contract."""
    params = inspect.signature(forward_func).parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return has_var_kw, frozenset(params)


def _project_backbone_kwargs(unwrapped_model, model_kwargs):
    """Drop multimodal-only fields the model's own forward cannot accept (text teacher/reference).

    The backbone's forward signature is the modality ground truth: a MultimodalGPTModel takes
    **kwargs (keeps the media payload), a plain GPTModel names its args and rejects the rest. Descend
    PeftModel so a LoRA-wrapped text backbone is recognised too.
    """
    mm_present = _MM_ONLY_FIELDS.intersection(model_kwargs)
    if not mm_present:
        return model_kwargs
    backbone = unwrapped_model
    while isinstance(backbone, PeftModel):
        backbone = backbone.base_model.model
    forward_func = getattr(backbone.forward, '__func__', backbone.forward)
    has_var_kw, named = _backbone_forward_interface(forward_func)
    if has_var_kw:
        return model_kwargs
    for key in mm_present:
        if key not in named:
            model_kwargs.pop(key)
    return model_kwargs


def _has_lora_or_override(module):
    return (getattr(module, 'base_layer', None) is not None or getattr(module, 'original_module', None) is not None
            or hasattr(module, 'lora_A') or 'forward' in vars(module)
            or any('lora' in name.lower() for name, _ in module.named_parameters()))


def _resolve_megatron_fused_logps_target(unwrapped_model):
    """Return ``(target, reason)`` where ``target`` is the eligible GPT/Hybrid chunk or None."""
    from peft import PeftModel
    target = unwrapped_model
    while isinstance(target, PeftModel):
        target = target.base_model.model
    try:
        from mcore_bridge.model.gpt_model import GPTModel as BridgeGPTModel
        from mcore_bridge.model.hybrid_model import HybridModel as BridgeHybridModel
        from mcore_bridge.model.mm_gpt_model import MultimodalGPTModel as BridgeMultimodalModel
    except ImportError:
        return None, 'mcore_bridge unavailable'
    outer = target
    if isinstance(target, BridgeMultimodalModel):
        target = getattr(target, 'language_model', None)
        if target is None:
            return None, 'multimodal language_model missing'
    is_gpt = isinstance(target, BridgeGPTModel)
    is_hybrid = isinstance(target, BridgeHybridModel)
    if not (is_gpt or is_hybrid):
        return None, f'unsupported megatron model {type(target).__name__}'
    if is_hybrid and not getattr(target, 'supports_output_processor', False):
        return None, 'HybridModel output_processor requires megatron-core >= 0.21'
    if not getattr(target, 'post_process', False):
        return None, 'model chunk is not a post-process stage'
    import inspect
    if 'output_processor' not in inspect.signature(type(outer).forward).parameters:
        return None, f'{type(outer).__name__}.forward has no output_processor hook'
    if 'output_processor' not in inspect.signature(type(target).forward).parameters:
        return None, f'{type(target).__name__}.forward has no output_processor hook'
    if is_gpt:
        if type(target)._postprocess is not BridgeGPTModel._postprocess:
            return None, 'custom _postprocess implementation'
        if type(target)._forward_output_layer is not BridgeGPTModel._forward_output_layer:
            return None, 'custom output-layer logits transform'
    cfg = getattr(target, 'config', None)
    if getattr(cfg, 'task_type', 'causal_lm') != 'causal_lm':
        return None, f'task_type={getattr(cfg, "task_type", None)!r}'
    if getattr(cfg, 'sequence_parallel', False):
        return None, 'sequence_parallel enabled'
    if getattr(cfg, 'defer_embedding_wgrad_compute', False):
        return None, 'defer_embedding_wgrad_compute enabled'
    if getattr(cfg, 'fp8', None) or getattr(cfg, 'fp4', None):
        return None, 'low-precision output layer'
    if getattr(cfg, 'use_mup', False):
        return None, 'MuP output scaling'
    output_layer = getattr(target, 'output_layer', None)
    if output_layer is None:
        return None, 'output_layer missing'
    if _has_lora_or_override(output_layer):
        return None, 'LoRA or overridden output_layer'
    if getattr(target, 'share_embeddings_and_output_weights', False):
        embedding = getattr(target, 'embedding', None)
        if embedding is not None and _has_lora_or_override(embedding):
            return None, 'LoRA on tied embedding'
    weight = getattr(output_layer, 'weight', None)
    if weight is None and not getattr(target, 'share_embeddings_and_output_weights', False):
        return None, 'output_layer.weight missing'
    if weight is not None and weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None, f'unsupported output dtype {weight.dtype}'
    return target, None


def _fused_megatron_logps(hidden, labels, context, temperature, return_entropy):
    from megatron.core import mpu

    from twinkle.kernel.ops.fused_linear_selective_log_softmax import chunked_fused_linear_selective_log_softmax
    from twinkle.model.fused_log_probs import readable_param
    if labels is None:
        raise ValueError('fused log probabilities require labels')
    if hidden.shape[:-1] != labels.shape:
        raise ValueError(f'hidden states {tuple(hidden.shape)} do not match labels {tuple(labels.shape)}')
    masked_labels = labels.masked_fill(labels == -100, 0)
    tp_group = getattr(context.output_layer, 'tp_group', None)
    if tp_group is None and mpu.get_tensor_model_parallel_world_size() > 1:
        tp_group = mpu.get_tensor_model_parallel_group()
    bias = None if getattr(context.output_layer, 'skip_bias_add', False) else context.bias()
    with readable_param(context.weight()) as weight, readable_param(bias) as bias:
        # vocab_size stays None: the softmax covers the full padded output width, matching
        # token_logps_from_logits / vocab-parallel CE. Pass the actual vocab size here if the dense
        # path ever starts masking padded output columns.
        result = chunked_fused_linear_selective_log_softmax(
            hidden,
            weight,
            masked_labels,
            temperature,
            return_entropy,
            bias=bias,
            tp_group=tp_group,
        )
    if return_entropy:
        return result
    return result, None


def _last_valid_positions(processor, batch, output_tensor):
    """CP-reassembled output plus each record's last-valid-token position (shared machinery
    for the seq_cls pool and the decision readout).

    Returns ``(tensor, last_idx, packed)``: non-packed gives positions inside each ``[b, s]``
    row; packed gives flat positions into the single ``[1, total]`` row (each segment ends at
    ``cu_seqlens_q[i + 1] - 1``).
    """
    _packed = batch.get('packed_seq_params')
    cu_seqlens_q = getattr(_packed, 'cu_seqlens_q', None) if _packed is not None else None
    tensor = processor.postprocess_tensor_cp(output_tensor, cu_seqlens=cu_seqlens_q)
    if _packed is None:
        _am = batch.get('attention_mask')
        if _am is None:
            _am = batch.get('attention_mask_2d')
        if _am is None:
            # No mask in the batch (the collator right-pads without emitting one): the final
            # position, exactly what transformers does when handed no mask.
            last_idx = torch.full((tensor.shape[0], ), tensor.shape[1] - 1, dtype=torch.long, device=tensor.device)
        else:
            # attention_mask_2d compatibility: a 4D mask collapses to per-row validity.
            if _am.dim() > 2:
                _am = (~_am).sum(dim=(1, 2)) > 0
            last_idx = processor._last_valid_indices(_am.long())
        return tensor, last_idx, False
    # PackedSeqParams carries no per-sequence seq_lens: segment i ends at cu_seqlens_q[i+1] - 1.
    # Also align device/dtype: the collator stages cu_seqlens on CPU while the readout indexes CUDA.
    last_idx = (_packed.cu_seqlens_q[1:] - 1).to(device=tensor.device, dtype=torch.long)
    return tensor, last_idx, True


@dataclass
class MegatronOptimizerGroup(BaseOptimizerGroup):
    """Optimizer group for Megatron training.

    Similar to OptimizerGroup but adapted for Megatron's distributed training.
    """
    # Megatron-specific fields
    _last_step_success: bool = True

    def __post_init__(self):
        if self._device_mesh.data_world_size > 1:
            from megatron.core import mpu

            # LoRA handles share the replica's ranks. Creating a group per handle
            # leaves its communicator alive after the handle is released.
            self._dp_group = mpu.get_data_parallel_group(with_context_parallel=False)
        train_metrics = [
            LossMetric(self._device_mesh, self._dp_group),
            TrainMetric(self._device_mesh, self._dp_group),
        ]
        self.train_status = TrainStatus(metrics=train_metrics)

        eval_metrics = [
            LossMetric(self._device_mesh, self._dp_group, is_training=False),
            TrainMetric(self._device_mesh, self._dp_group),
        ]
        self.eval_status = TrainStatus(metrics=eval_metrics)

    def _get_lr(self):
        _lrs = []
        if self.optimizer is None:
            return _lrs
        _default_lr = _first_optimizer_lr(self.optimizer)
        for param_group in self.optimizer.param_groups:
            _lrs.append(param_group.get('lr', _default_lr))
        return _lrs


_default_adapter_name = ''


@remote_class(execute='all')
class MegatronModel(TrainableModel, nn.Module, CheckpointEngineMixin, DeltaTrainerMixin, MegatronDeltaBackend):

    _mcore_async_queue = None

    def __repr__(self) -> str:
        # nn.Module.__repr__ dumps the full tree and raises on the driver-side handle; ray interpolates
        # argument reprs into errors, so keep it short and shell-safe, like TransformersModel.
        return f'{type(self).__name__}(model_id={getattr(self, "model_id", None)!r})'

    def __init__(
        self,
        model_id: str,
        config: Optional[PretrainedConfig] = None,
        ddp_config: Optional[Dict[str, Any]] = None,
        device_mesh: Optional[DeviceMesh] = None,
        mixed_precision: Literal['no', 'fp16', 'bf16'] = 'bf16',
        load_weights: bool = True,
        recompute_granularity: Optional[str] = 'full',  # Activation checkpointing
        recompute_method: Optional[str] = 'uniform',
        recompute_num_layers: Optional[int] = 1,
        recompute_modules: Optional[list] = None,  # Modules to recompute
        vit_gradient_checkpointing: Optional[bool] = None,
        vit_gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
        new_special_tokens: Optional[List[str]] = None,
        bridge_backend='mcore-bridge',
        align_grad_reduce: bool = True,
        nccl_comm_warmup: bool = False,
        attn_impl: Optional[str] = None,
        fused_log_probs: bool = False,
        **kwargs,
    ):
        # Must land before backend imports can create a CUDA context (the driver latches
        # CUDA_DEVICE_MAX_CONNECTIONS at context creation).
        if MegatronStrategy.uses_fsdp(ddp_config):
            os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '32'
        else:
            os.environ.setdefault('CUDA_DEVICE_MAX_CONNECTIONS', '1')
        # Before the first CUDA allocation: shape-varying packed batches fragment the default
        # allocator (see enable_expandable_segments_if_requested).
        from twinkle.utils.torch_utils import enable_expandable_segments_if_requested

        enable_expandable_segments_if_requested()
        requires('megatron_core')
        nn.Module.__init__(self)
        from twinkle.patch.megatron_peft import MegatronPeft

        self.model_id = model_id
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._model_path = HubOperation.download_model(model_id, revision=kwargs.pop('revision', None))
        # Default to the resolved local dir, not the raw id: a hub scheme (ms://) is not a valid
        # AutoTokenizer repo id, and the decision head / vocab-resize paths load the tokenizer directly.
        self.tokenizer_id = kwargs.pop('tokenizer_id', self._model_path)
        self._default_tokenizer = None
        self.use_distributed_optimizer = kwargs.pop('use_distributed_optimizer', True)
        self.variable_seq_lengths = kwargs.get('variable_seq_lengths', True)
        self._fused_log_probs = bool(fused_log_probs)
        self._router_replay_enabled = bool(kwargs.pop('enable_router_replay', False))
        self._router_replay_applied = False
        if self._router_replay_enabled:
            kwargs['moe_enable_routing_replay'] = True
        # MTP freeze has a single owner (the bridge: mtp_freeze -> gpt_model._freeze_mtp at build time);
        # read non-destructively (get, not pop) so the value reaches the bridge; keep _mtp.frozen only.
        torch_util.set_device()
        # mcore requires an initialised process group even at world_size==1.
        self._try_init_process_group(force=True)
        # MindSpeed must patch before mcore_bridge imports its patcher, otherwise
        # mcore_bridge pulls in megatron.core/TE too early on NPU.
        ensure_mindspeed_adaptor_patched()
        requires('mcore_bridge')
        import mcore_bridge  # noqa: F401
        finalize_megatron_npu_patches()
        # Route batched pipeline P2P through the WORLD group to avoid subgroup-P2P PP hangs.
        # Forward-first op order first: the WORLD patch wraps _batched_p2p_ops and must wrap that order.
        from twinkle.patch.megatron_p2p import MegatronBatchedP2PGroupPatch, MegatronP2PForwardFirstPatch
        apply_patch(None, MegatronP2PForwardFirstPatch())
        apply_patch(None, MegatronBatchedP2PGroupPatch())
        # Parallelize torch DCP checkpoint reads (mcore optimizer/RNG resume) for faster loading.
        from twinkle.patch.torch_dcp_reader import TorchDCPParallelReaderPatch
        apply_patch(None, TorchDCPParallelReaderPatch())
        # Skip slow, redundant torch DCP shard validation during mcore checkpoint save/load.
        from twinkle.patch.torch_dcp_validation import MegatronDCPValidationPatch
        apply_patch(None, MegatronDCPValidationPatch())

        kwargs.update({
            'recompute_granularity': recompute_granularity,
            'recompute_modules': recompute_modules,
            'recompute_method': recompute_method,
            'recompute_num_layers': recompute_num_layers,
            'variable_seq_lengths': self.variable_seq_lengths,
        })
        seed = kwargs.pop('seed', None) or seed_from_env(42)
        model_loader: Optional[ModelLoaderProtocol] = kwargs.pop('model_loader', None)
        # A built nn.Module cannot cross the Ray worker boundary: the driver ships the decision
        # loader's (module, class) NAME and this worker replays the build (see _attach_task_head).
        task_head_loader = kwargs.pop('task_head_loader', None)
        task = kwargs.pop('task', None)
        self._mtp_freeze_intent = bool(kwargs.get('mtp_freeze', False))
        # Non-destructive: num_labels must stay in kwargs to reach ModelConfig for the seq_cls head.
        num_labels = kwargs.get('num_labels', None)
        if config is not None:
            self.hf_config = config
        elif model_loader is not None:
            self.hf_config = model_loader.process_config(model_loader.build_config(self._model_path))
        else:
            from transformers import AutoConfig

            # Fallback path (no ModelLoader): this config load may execute the checkpoint's own
            # Python. State it loudly -- the same advisory class as a hardcoded trust_remote_code.
            logger.warning_once(
                'loading %s with trust_remote_code=True: the checkpoint\'s own Python code '
                'will execute inside this process. Only use checkpoints you trust.', self._model_path)
            self.hf_config = AutoConfig.from_pretrained(self._model_path, trust_remote_code=True)
        if new_special_tokens:
            self._extend_vocab_for_new_special_tokens(new_special_tokens)
        self.strategy = MegatronStrategy(
            self._model_path,
            self.device_mesh,
            mixed_precision=mixed_precision,
            config=self.hf_config,
            ddp_config=ddp_config or {},
            seed=seed,
            use_distributed_optimizer=self.use_distributed_optimizer,
            bridge_backend=bridge_backend,
            align_grad_reduce=align_grad_reduce,
            nccl_comm_warmup=nccl_comm_warmup,
            attn_impl=attn_impl,
            **kwargs)
        self.model: List[nn.Module] = self.strategy.create_megatron_model(load_weights)
        if task_head_loader is not None or task is not None:
            self._attach_task_head(task or 'decision', task_head_loader, num_labels)
        if vit_gradient_checkpointing is not None:
            self._apply_vit_gradient_checkpointing(vit_gradient_checkpointing, vit_gradient_checkpointing_kwargs)
        if new_special_tokens:
            # The rows added by the vocab raise above are zero-filled by mcore; give them real values before
            # the optimizer group snapshots the parameters below.
            self._initialize_new_special_token_embeddings()

        self._model_wrapped = False
        self._finish_config = False
        # MTP bookkeeping (pass gating, one-shot trainability warning, loss-tracker draining)
        # lives in the MtpTrainingState instance; the model keeps thin same-named shells below.
        self._mtp = MtpTrainingState()
        # The bridge froze the MTP heads at build time, before the optimizer snapshots requires_grad;
        # twinkle only records the intent for the LoRA warn_if_not_trainable / export paths.
        self._mtp.frozen = self._mtp_freeze_intent
        # This correctly handles vocab sharding in Tensor Parallelism
        self.optimizer_group: Dict[str, MegatronOptimizerGroup] = {
            _default_adapter_name: self._construct_default_optimizer_group()
        }
        self.optimizer_group[_default_adapter_name].adapter_name = _default_adapter_name
        self.active_group = _default_adapter_name
        MegatronPeft().__call__()
        from twinkle.patch.megatron_clip_chunk import patch_megatron_clip_chunk

        patch_megatron_clip_chunk()

    def _head_model_path(self) -> str:
        """Where the decision families' loader replays its build from."""
        return self._model_path

    def _task_head_host(self) -> nn.Module:
        """The module the heads hang on: the last-PP chunk, unwrapped -- the same
        object the forward_step readout resolves heads on."""
        return self.strategy.unwrap_model([self.model[-1]])[0]

    def _task_head_is_master(self) -> bool:
        """Exactly one rank writes the head file: the last pipeline stage's DP-replicate-0 /
        TP-replicate-0 member. A global rank-0 test never fires under PP>1 (rank 0 holds no head),
        and a plain DP-group rank test fires on EVERY context-parallel rank (cp_size writers racing).
        """
        if not dist.is_initialized():
            return True
        from megatron.core import mpu
        return (mpu.is_pipeline_last_stage() and mpu.get_tensor_model_parallel_rank() == 0
                and mpu.get_data_parallel_rank(with_context_parallel=True) == 0)

    def _task_head_carries_on_this_rank(self) -> bool:
        """Only the last pipeline stage carries heads; a missing head elsewhere is the
        PP layout, not a deployment mismatch, so load must not fail there."""
        if not dist.is_initialized():
            return True
        from megatron.core import mpu
        return mpu.is_pipeline_last_stage()

    _task_head_builder_name: str = 'megatron_build_task_head'

    def _attach_task_head(self, task, task_head_loader=None, num_labels=None) -> None:
        """Build the readout task's head worker-side and attach it to the last-PP chunk.

        Building and its validation live on the shared TrainableModel lifecycle
        (``_build_task_head``); attachment rules (which module, which names) live on
        the task's spec (``twinkle.model.tasks``); placement here stays BEFORE the
        strategy wraps the chunks, and only the last pipeline stage produces the
        output the head reads.
        """
        from megatron.core import mpu
        if not mpu.is_pipeline_last_stage():
            return
        spec_obj = get_task_spec_obj(task)
        head = self._build_task_head(task, task_head_loader, num_labels)
        spec_obj.attach_megatron(self.model[-1], head)

    def _apply_vit_gradient_checkpointing(self, enabled: bool, gc_kwargs: Optional[Dict[str, Any]]) -> None:
        """Checkpoint each HF vision tower of a multimodal mcore model.

        mcore builds the tower under ``visual`` on the first PP stage only; tower names come from
        ``model_meta.visual_cls._vision_tower`` so this stays model-agnostic. The global recompute
        knobs do not reach the external tower, hence its own switch. Worker-side: touches real
        modules; ``enable_input_require_grads`` keeps gradients flowing through a checkpointed
        tower when the input embedding is frozen (LoRA / quantized).
        """
        from twinkle.utils import deep_getattr
        for chunk in self.model:
            core = chunk
            while hasattr(core, 'module'):  # unwrap DDP / Float16Module down to the mcore model
                core = core.module
            visual = getattr(core, 'visual', None)
            if visual is None:  # not the first pipeline stage, or a plain LLM
                continue
            visual_cls = getattr(getattr(core, 'model_meta', None), 'visual_cls', None)
            for tower_name in (getattr(visual_cls, '_vision_tower', None) or []):
                tower = deep_getattr(visual, tower_name)
                if tower is not None:
                    set_vision_tower_checkpointing(tower, tower_name, enabled, gc_kwargs, input_require_grads=True)

    def _extend_vocab_for_new_special_tokens(self, new_special_tokens: List[str]) -> None:
        """Grow the tokenizer vocab and raise ``hf_config.vocab_size`` to match.

        mcore builds VocabParallelEmbedding FROM ``hf_config.vocab_size``, so the vocab must be
        raised BEFORE the strategy is constructed (unlike the transformers path, which resizes
        after load). The 128 alignment keeps the vocab evenly divisible across TP shards.
        """
        processor = self._default_tokenizer
        if processor is None:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained(self.tokenizer_id, trust_remote_code=True)
            self._default_tokenizer = processor
        tokenizer = unwrap_tokenizer(processor)
        added = tokenizer.add_special_tokens({'additional_special_tokens': list(new_special_tokens)})
        if added:
            text_config = self.hf_config.get_text_config()
            new_vocab_size = ((len(tokenizer) + 127) // 128) * 128
            if text_config.vocab_size < new_vocab_size:
                text_config.vocab_size = new_vocab_size

    def _initialize_new_special_token_embeddings(self) -> None:
        """Re-initialize the zero-filled rows of the just-added tokens on the sharded modules.

        Uses mcore's own ``init_method`` with an all-zero-row mask, per TP shard and PP stage
        (missing modules yield None), skipping tied output layers; runs before the optimizer
        group snapshots the parameters.
        """
        from twinkle.utils import deep_getattr
        for chunk in self.model:
            model = chunk
            while hasattr(model, 'module'):  # unwrap DDP / Float16Module down to the mcore model
                model = model.module
            init_method = model.config.init_method
            if hasattr(model, 'language_model'):  # multimodal: the decoder carries the embeddings
                model = model.language_model
            for key in ('embedding.word_embeddings', 'output_layer'):
                if key == 'output_layer' and model.share_embeddings_and_output_weights:
                    continue  # tied to the input embedding, already initialized above
                module = deep_getattr(model, key)
                if module is None:
                    continue  # this pipeline stage does not carry the module
                initialize_mask = (module.weight == 0).all(dim=-1)
                num_to_initialize = int(initialize_mask.sum().item())
                if num_to_initialize == 0:
                    continue
                from megatron.core import mpu
                if mpu.get_data_parallel_rank() == 0:
                    logger.info(f'Initializing {num_to_initialize} zero rows of {key!r} for new special tokens.')
                tensor = module.weight.new_empty(num_to_initialize, module.weight.shape[1])
                module.weight.data[initialize_mask] = init_method(tensor)
                if getattr(module.weight, 'main_param', None) is not None:
                    module.weight.main_param.copy_(module.weight.view(-1))

    def _should_bind_device_id_for_process_group(self, backend: str) -> bool:
        # Keep NCCL's device binding behavior, but avoid binding HCCL's default
        # PG so Megatron's later Gloo DP groups stay decoupled on NPU.
        return backend == 'nccl'

    def _construct_default_optimizer_group(self):
        return MegatronOptimizerGroup(
            loss_instance=CrossEntropyLoss(reduction='sum'),
            template=Template(self.tokenizer_id),
            processor=InputProcessor(self.device_mesh, framework='megatron', **self._processor_kwargs()),
            _device_mesh=self.device_mesh,
        )

    def _processor_kwargs(self) -> dict:
        """The model-owned input-layout knobs the processor must cut the batch with: the CP layout
        lives on the mcore config (``cp_partition_mode_of``), so the processor's split and the
        model's gather undo the same cut instead of both defaulting separately."""
        from mcore_bridge.utils import cp_partition_mode_of

        config = getattr(getattr(self.strategy, 'bridge', None), 'config', None)
        return {'cp_partition_mode': cp_partition_mode_of(config)}

    def _lazy_wrap_model(self):
        if not self._model_wrapped:
            self.model = self.strategy.wrap_model(self.model)
            self._model_wrapped = True

    def _maybe_apply_router_replay(self):
        """Lazily apply the (global, idempotent) dispatcher patch once, when routing replay is
        enabled; deferred so non-MoE or replay-disabled runs never touch it."""
        if not self._router_replay_enabled or self._router_replay_applied:
            return
        RouterReplay.apply_router_replay_patch()
        self._router_replay_applied = True

    def _lazy_finish_param_config(self):
        if self._finish_config:
            return
        self._finish_config = True
        optimizer = self.optimizer_group[self._get_default_group()].optimizer
        self.strategy.finish_param_config(self.model, optimizer)

    def _get_default_group(self):
        """Get the only group has optimizer, else return the default one"""
        if len(self.optimizer_group) == 1:
            return next(iter(self.optimizer_group))
        return self.active_group

    @remote_function()
    def forward(self, *, inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]], **kwargs):
        raise NotImplementedError('Megatron only supports `forward_backward` and `forward_only`')

    # MTP training: thin shells over the MtpTrainingState instance; the same-named methods stay
    # so subclass overrides and duck-typed callers (``getattr(model, 'pop_mtp_metrics')``) keep resolving.
    def _mtp_training_enabled(self, *, forward_only: bool, task: str, disable_lora: bool) -> bool:
        return self._mtp.training_enabled(self, forward_only=forward_only, task=task, disable_lora=disable_lora)

    @remote_function(collect='last_pp_first', lazy_collect=False)
    def pop_mtp_metrics(self, loss_scale: Optional[float] = None) -> dict[str, float]:
        """Drain megatron's MTP loss tracker; see :meth:`MtpTrainingState.pop`."""
        if loss_scale is None and getattr(self.strategy.config, 'calculate_per_token_loss', False):
            # Per-token normalization already averaged the tracker across microbatches.
            loss_scale = 1.0
        return self._mtp.pop(loss_scale)

    # No sync: Ray actors run calls in submission order (PP's NCCL P2P pairs up without a barrier);
    # the return stays a reference, materialised only by a caller that reads it.
    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    @timed
    def forward_only(self,
                     *,
                     inputs: Union[InputFeature, List[InputFeature], List[Trajectory]],
                     micro_batch_size: Optional[int] = None,
                     **kwargs):
        """Forward pass without gradient computation.

        Args:
            inputs: Model inputs.
            **kwargs: ``output_frame`` / ``output_fields`` ride through to
                :meth:`forward_backward`, which validates them and projects the public return
                when ``output_frame='response'`` (per-sample response rows, frames declared in
                ``field_frames``; the internal tensors recorded on eval_status are untouched).

        Returns:
            Model outputs.
        """
        _, output_fields, _ = self.resolve_output_frame_request(kwargs)
        if output_fields is not None:
            # tuple rides dispatch untouched: a list would be sliced as a batch dimension.
            kwargs['output_fields'] = tuple(output_fields)
        stash_fields = tuple(kwargs.pop('_stash_fields', ()) or ())
        keep_logits_on_device = bool(kwargs.pop('_keep_logits_on_device', False))
        if keep_logits_on_device:
            from twinkle.utils.ipc import cuda_ipc_supported

            cp_size = getattr(self.device_mesh, 'cp_world_size', 1) or 1
            if not cuda_ipc_supported():
                logger.warning_once('MegatronModel CUDA IPC logits transport is unavailable on this platform; '
                                    'using host transport.')
                keep_logits_on_device = False
            elif cp_size > 1:
                logger.warning_once('MegatronModel CUDA IPC logits transport requires CP=1; using host transport.')
                keep_logits_on_device = False
        if keep_logits_on_device:
            kwargs['_keep_logits_on_device'] = True
        response_rows = self._capture_response_rows(inputs)
        if response_rows is not None:
            # Row identity for the response projection, captured before the feature split.
            kwargs['_response_rows'] = response_rows
        # bf16 kernels make a row's pooled score depend on the rows batched with it, so score one row per
        # forward. ``compute_loss`` defaults as in ``forward_backward``.
        compute_loss = kwargs.get('compute_loss', not kwargs.get('disable_lora', False))
        if not get_task_spec(kwargs.get('task', 'causal_lm')).token_level_labels and not compute_loss:
            micro_batch_size = 1
        self._lazy_wrap_model()
        changed = []
        if not getattr(self, '_eval_mode', False):
            # Only modules that were training need toggling; a permanently eval model skips the scan.
            for chunk in self.model:
                for module in chunk.modules():
                    if module.training:
                        module.training = False
                        changed.append(module)
        try:
            result = self.forward_backward(
                inputs=inputs, micro_batch_size=micro_batch_size, forward_only=True, **kwargs)
            remaining_stash = stash_fields
            if keep_logits_on_device and result.get('logits'):
                logits_rows = result['logits']
                if all(isinstance(row, torch.Tensor) and row.device.type == 'cuda' for row in logits_rows):
                    from twinkle.utils.ipc import export_cuda_ipc_rows

                    result['logits'] = export_cuda_ipc_rows(logits_rows)
                    remaining_stash = tuple(field for field in stash_fields if field != 'logits')
                else:
                    logger.warning_once('MegatronModel logits were not kept on CUDA; using host transport.')
            if remaining_stash:
                from twinkle.infra.dispatch import _stash_channels
                result = _stash_channels(result, remaining_stash)
            return result
        finally:
            for module in changed:
                module.training = True

    def _project_response_output(self,
                                 model_output,
                                 inputs,
                                 response_rows,
                                 optimizer_config,
                                 *,
                                 keep_logits_on_device=False):
        """Flatten the megatron micro-batch layout to rows, then run the shared projection.

        ``inputs`` is the unpacked micro-batch dict list; per micro-batch labels/completion_mask
        are [b_mb, L] tensors. variable_seq_lengths keeps the token channels as per-micro-batch
        tensors -- flattened to rows here so the projection indexes row-wise uniformly.
        """
        labels_rows = []
        completion_rows = []
        for mb in inputs:
            mb_labels = mb.get('labels')
            if mb_labels is None:
                raise ValueError('output_frame="response" requires labels in the forward batch')
            mb_completion = mb.get('completion_mask')
            row_count = mb_labels.shape[0] if hasattr(mb_labels, 'shape') else len(mb_labels)
            for i in range(row_count):
                labels_rows.append(mb_labels[i])
                completion_rows.append(mb_completion[i] if mb_completion is not None else None)
        completion_mask = completion_rows if all(c is not None for c in completion_rows) else None
        if completion_mask is None and any(c is not None for c in completion_rows):
            raise ValueError('inconsistent completion_mask presence across micro-batches')
        projected = dict(model_output)
        for key in ('logps', 'values', 'entropies'):
            channel = projected.get(key)
            if isinstance(channel, list):
                projected[key] = [row for tensor in channel for row in tensor]
        projected = self.project_response_frame(
            projected,
            labels=labels_rows,
            completion_mask=completion_mask,
            rows=response_rows,
            tokenizer=optimizer_config.template,
            keep_logits_on_device=keep_logits_on_device)
        logits_rows = projected.get('logits')
        if (keep_logits_on_device and logits_rows is not None
                and all(isinstance(row, torch.Tensor) and row.device.type == 'cuda' for row in logits_rows)):
            _, tp_rank, tp_size = vocab_parallel_context()
            if tp_size > 1:
                try:
                    from megatron.core import parallel_state as mpu

                    dp_rank = int(mpu.get_data_parallel_rank())
                except (ImportError, AttributeError, AssertionError, OSError):
                    dp_rank = 0
                projected['_vocab_parallel_logits'] = {
                    'field': 'logits',
                    'tp_rank': tp_rank,
                    'tp_size': tp_size,
                    'dp_rank': dp_rank,
                }
        return projected

    def _build_micro_batch_plan(self, inputs, config, processor, mpu):
        """Plan token-budget micro-batches, agreeing on the count across model DP ranks.

        mcore's schedule iterations and the grad all-reduce run per rank, so every
        data-parallel rank must execute the same number of micro-batches; the shared
        all-gather loop (:func:`agree_micro_batch_count`) lifts all ranks to the largest
        count, which the order-preserving packer can always reach exactly by splitting
        groups.
        """
        lengths = [sequence_length(model_input) for model_input in inputs]
        uniform_rows = self.variable_seq_lengths or len(set(lengths)) == 1
        padding_free = processor.padding_free or processor._any_packing(inputs)

        def plan_fn(min_micro_batches):
            if not uniform_rows:
                # variable_seq_lengths=False only holds when every row is one length; raise inside the
                # planner so the all-gather still runs (a rank-local raise would hang the others).
                raise ValueError('dynamic_batching pads each micro-batch to its own max length, so differing row '
                                 f'lengths {sorted(set(lengths))} require variable_seq_lengths=True on MegatronModel.')
            return plan_micro_batches_contiguous(
                lengths, config, padding_free=padding_free, min_micro_batches=min_micro_batches)

        dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
        if dist.get_world_size(dp_group) == 1:
            return plan_fn(1)
        return agree_micro_batch_count(plan_fn, config=config, dp_group=dp_group, input_count=len(inputs))

    def generate(self, *args, **kwargs):
        """Refuse in-place generation rather than approximate it.

        A ``TransformersSampler`` facade forwards ``generate`` to the model it wraps. That is sound for a
        ``TransformersModel`` whose weights an inference engine can read, but not here: Megatron keeps
        weights sharded across TP/PP ranks under Megatron's own parameter names, a layout no sampling
        engine understands. Failing loudly beats silently generating from a partial, renamed view.
        """
        raise NotImplementedError(
            'MegatronModel cannot generate in place: its weights are sharded across TP/PP ranks under '
            'Megatron parameter names, which no inference engine reads. Use a dedicated sampler '
            '(vLLM/SGLang/Transformers) that loads its own copy of the weights.')

    def generate_stream(self, *args, **kwargs):
        """Streaming counterpart of :meth:`generate`, refused for the same reason.

        Deliberately a plain method rather than a generator function: the refusal must fire when the method
        is called, not only when a returned iterator is consumed, so a facade surfaces it at the call site.
        """
        raise NotImplementedError(
            'MegatronModel cannot generate in place: its weights are sharded across TP/PP ranks under '
            'Megatron parameter names, which no inference engine reads. Use a dedicated sampler '
            '(vLLM/SGLang/Transformers) that loads its own copy of the weights.')

    @remote_function(collect='mean')
    @timed
    def calculate_loss(self, **kwargs):
        """Report the loss the fused forward already recorded on its status.

        Megatron computes the loss inside forward_backward's schedule, so there is no separate
        loss pass to re-run: read the value the last forward recorded (same call-after-forward
        contract as TransformersModel.calculate_loss).
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        is_training = optimizer_config.last_forward_training
        if is_training is None:
            is_training = False
        status = optimizer_config.train_status if is_training else optimizer_config.eval_status
        loss = (status.outputs or {}).get('loss')
        if loss is None:
            raise ValueError('calculate_loss requires a forward that recorded a loss first.')
        return float(loss)

    @remote_function()
    def backward(self, **kwargs):
        raise NotImplementedError('Megatron only supports `forward_backward` and `forward_only`')

    def _before_backward_schedule(self, optimizer_config: MegatronOptimizerGroup) -> None:
        """Prepare model-specific state after validation and before running the training schedule."""

    def _distributed_training_scope(self, operation: str | None = None) -> contextlib.AbstractContextManager[None]:
        """Let runtimes observe failures in an operation that can affect other ranks."""
        return contextlib.nullcontext()

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    @timed
    def forward_backward(self,
                         *,
                         inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]],
                         micro_batch_size: Optional[int] = None,
                         loss_key: Optional[str] = None,
                         loss_weight: float = 1.0,
                         finalize_gradients: bool = True,
                         **kwargs):
        """Combined forward and backward pass using Megatron's scheduler.

        No sync: every rank is a Ray actor fed by this one caller, so the ranks run the call in
        submission order and PP's NCCL P2P pairs up without a driver-side barrier; the return is
        a reference. ``get_forward_backward_func()`` picks the schedule (1F1B / interleaved /
        no-pipeline) and accumulates gradients across microbatches.

        Args:
            inputs: A single batch dict, a list of batch dicts (num_microbatches=len(inputs)),
                or an iterator yielding batch dicts.
            micro_batch_size: split and trains by `micro_batch_size`

        Returns:
            Average loss value across all microbatches.
        """
        self._lazy_wrap_model()
        self._lazy_finish_param_config()
        from functools import partial
        from megatron.core import parallel_state as mpu
        from megatron.core.pipeline_parallel import get_forward_backward_func

        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        disable_lora = kwargs.pop('disable_lora', False)
        temperature = float(kwargs.pop('temperature', 1.0))
        forward_only = kwargs.pop('forward_only', False)
        return_outputs = kwargs.pop('return_outputs', True)
        output_frame = kwargs.pop('output_frame', 'sequence')
        output_fields = frozenset(kwargs.pop('output_fields', None) or ())
        response_rows = kwargs.pop('_response_rows', None)
        keep_logits_on_device = bool(kwargs.pop('_keep_logits_on_device', False))
        if keep_logits_on_device and getattr(self.device_mesh, 'cp_world_size', 1) > 1:
            keep_logits_on_device = False
        inputs, kwargs = self._rollout_features(inputs, kwargs, lift=not forward_only)
        # Per-call opt-in to skip the configured loss and return logps only (empty-loss probe);
        # megatron's calculate_loss is a raise, so eval_loss depends on forward_only computing it here.
        compute_loss = kwargs.pop('compute_loss', not (forward_only and disable_lora))
        task = kwargs.pop('task', 'causal_lm')
        return_logits = (
            kwargs.pop('return_logits', False) or 'logits' in output_fields
            or (task == 'value' and 'values' in output_fields))
        # MoE routing replay (R2/R3): the driver passes the MODE scalar, resolved below to this
        # backend's action. Popped before loss_extra_kwargs_per_mb so it never reaches the loss.
        router_replay_mode = kwargs.pop('router_replay_mode', None)
        router_replay_manual_cleanup = kwargs.pop('router_replay_manual_cleanup', False)
        optimizer_config = self.optimizer_group[adapter_name]
        loss_instance = optimizer_config.get_loss(loss_key)
        if not inputs:
            raise ValueError('inputs empty, check your DataLoader outputs')
        if forward_only and not finalize_gradients:
            raise ValueError('forward_only does not support finalize_gradients=False')
        if not forward_only and not finalize_gradients and self.strategy.uses_fsdp(self.strategy.ddp_config):
            ddp_config = getattr(self.model[0], 'ddp_config', None)
            sharding_strategy = getattr(
                ddp_config,
                'data_parallel_sharding_strategy',
                self.strategy.ddp_config.get('data_parallel_sharding_strategy'),
            )
            if sharding_strategy in {'optim_grads', 'optim_grads_params'}:
                raise ValueError('Deferred backward is not supported by Megatron-FSDP with gradient sharding '
                                 f'({sharding_strategy}); use data_parallel_sharding_strategy="no_shard" or "optim".')
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        if isinstance(inputs, dict):
            inputs = [inputs]
        precollated = is_precollated(inputs)
        completing_pending = not forward_only and optimizer_config.pending_backward
        transactional = not forward_only and (not finalize_gradients or completing_pending)
        if transactional and precollated and loss_instance.sample_mean_micro_batches:
            raise NotImplementedError('precollated preference batches require single-RPC forward_backward')
        if not forward_only:
            optimizer_config.prepare_backward_transaction(finalize_gradients, loss_weight)
        local_batch_size = len(inputs)
        local_batch_normalizer = loss_instance.batch_normalizer(inputs) if transactional else None
        processor: InputProcessor = optimizer_config.processor
        assert isinstance(processor, InputProcessor), 'Set InputProcessor correctly before forwarding'

        if precollated:
            micro_batch_size = 1
        elif micro_batch_size is None:
            # Compatible with DPO
            micro_batch_size = min(2, len(inputs))
        unwrapped_model = self.strategy.unwrap_model(self.model)[0]
        # No config in the Megatron stack declares attention_mask_type; default it for decoder-only
        # causal_lm so the processor can tell the task is causal.
        attention_mask_type = getattr(unwrapped_model.config, 'attention_mask_type', None)
        if attention_mask_type is None and task == 'causal_lm':
            attention_mask_type = 'causal'
        # Token-budget micro-batching: the recipe passes the same batching keys the transformers
        # backend reads; pop them here so they never ride **kwargs into the strategy contexts below.
        mb_options = {
            key: kwargs.pop(key)
            for key in ('dynamic_batching', 'max_tokens_per_micro_batch', 'packing_algorithm') if key in kwargs
        }
        micro_batch_plan = [[index] for index in range(len(inputs))] if precollated else None
        plan_batch_size = local_batch_size
        if micro_batch_plan is None and mb_options.get('dynamic_batching'):
            if 'packing_algorithm' in mb_options:
                logger.warning('packing_algorithm is ignored by the megatron backend: micro-batches keep the input row '
                               'order (per-micro-batch loss kwargs, output assembly and the response projection all '
                               'consume sample order), so the packer runs contiguous, not ffd/kk.')
            micro_batch_config = MicroBatchConfig(
                micro_batch_size=micro_batch_size,
                dynamic_batching=True,
                max_tokens_per_micro_batch=mb_options.get('max_tokens_per_micro_batch'),
            )
            micro_batch_plan = self._build_micro_batch_plan(inputs, micro_batch_config, processor, mpu)
        elif micro_batch_plan is None and micro_batch_size is not None and get_task_spec(task).token_level_labels:
            # Packing can leave DP ranks with different fixed-stride micro-batch counts, deadlocking
            # MoE dispatch / grad all-reduce; agree on one count here (equal counts keep the split).
            dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            if dist.get_world_size(dp_group) > 1:
                flat_rows = [row for item in inputs for row in (item if isinstance(item, (list, tuple)) else [item])]
                packed = (
                    processor.padding_free or any(isinstance(item, (list, tuple)) for item in inputs)
                    or processor._any_packing(flat_rows))
                micro_batch_plan = equalize_packed_micro_batch_plan(
                    len(flat_rows),
                    micro_batch_size,
                    dp_group=dp_group,
                    packed=packed,
                    variable_length_ok=processor.padding_free or self.variable_seq_lengths)
                if micro_batch_plan is not None:
                    # The plan indexes the FLATTENED rows the processor's collate sees, not the
                    # packed groups `inputs` still holds here.
                    plan_batch_size = len(flat_rows)
        precollated_inputs = inputs
        inputs = processor(
            inputs,
            micro_batch_size=micro_batch_size,
            variable_seq_lengths=self.variable_seq_lengths,
            attention_mask_type=attention_mask_type,
            micro_batch_plan=micro_batch_plan,
        )
        # Get parallelism settings for sequence padding and splitting
        cp_size = self.device_mesh.cp_world_size
        _, tp_rank, tp_size = vocab_parallel_context()
        # MoE routing replay orchestration of this call (a null object when disabled or mode-less);
        # the per-microbatch dance lives in forward_step_func (pre_mb / post_mb).
        rr = RouterReplay(
            enabled=self._router_replay_enabled,
            mode=router_replay_mode,
            forward_only=forward_only,
            cp_size=cp_size,
            apply_patch=self._maybe_apply_router_replay)
        # Check actual sequence_parallel setting from model config
        # Bridge may auto-enable sequence_parallel for MoE models
        if self.variable_seq_lengths:
            seq_length = max(inp['input_ids'].shape[-1] for inp in inputs)
        else:
            original_seq_length = inputs[0]['input_ids'].shape[1] * (cp_size or 1)
            if cp_size > 1:
                divisor = 2 * cp_size
            elif self.strategy.sequence_parallel and self.device_mesh.tp_world_size > 1:
                divisor = self.device_mesh.tp_world_size
            else:
                divisor = 1

            if divisor > 1 and original_seq_length % divisor != 0:
                seq_length = original_seq_length + (divisor - original_seq_length % divisor)
            else:
                seq_length = original_seq_length

        num_microbatches = len(inputs)
        self._mtp.note_num_microbatches(num_microbatches)
        global_normalizer = None
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
        if transactional:
            local_normalizer = num_microbatches if local_batch_normalizer is None else local_batch_normalizer
            global_normalizer = global_loss_normalizer(local_normalizer, dp_cp_group, Platform.get_local_device(),
                                                       self.device_mesh.cp_world_size or 1)
        loss_plan = micro_batch_plan
        if loss_plan is None:
            if micro_batch_size is None or micro_batch_size <= 0:
                raise ValueError('micro_batch_size must be positive when the execution plan is unset')
            loss_plan = [
                list(range(start, min(start + micro_batch_size, len(precollated_inputs))))
                for start in range(0, len(precollated_inputs), micro_batch_size)
            ]
        micro_batch_scales = None
        if compute_loss and loss_instance.sample_mean_micro_batches:
            micro_batch_scales = sample_mean_micro_batch_scales(
                precollated_inputs, loss_instance, loss_plan, dp_cp_group, batch_size=plan_batch_size)
        loss_extra_kwargs_per_mb = slice_loss_kwargs(
            loss_instance, precollated_inputs, kwargs, loss_plan, batch_size=plan_batch_size)
        _mb_counter = [0]  # mutable counter for closure
        feed_mtp = self._mtp_training_enabled(forward_only=forward_only, task=task, disable_lora=disable_lora)
        if feed_mtp:
            # megatron logs its MTP loss only when the chunk is in training mode.
            for chunk in self.model:
                chunk.train()

        loss_require_logits = getattr(loss_instance, 'require_logits', False) or 'logits' in output_fields
        loss_require_logps = (
            getattr(loss_instance, 'require_logps', True) or bool({'logps', 'entropies'}.intersection(output_fields)))
        fused_requested = (
            self._fused_log_probs and task == 'causal_lm' and not feed_mtp
            and not getattr(loss_instance, 'fused_lm_head', False)
            and not getattr(loss_instance, 'require_values', False) and loss_require_logps and not loss_require_logits
            and not return_logits and not {'logits', 'values'}.intersection(output_fields))
        if fused_requested:
            ddp_config = getattr(self.strategy, 'ddp_config', None) or {}
            uses_fsdp = bool(getattr(self.strategy, 'uses_fsdp', None) and self.strategy.uses_fsdp(ddp_config))
            if ddp_config.get('overlap_param_gather') or uses_fsdp:
                fused_requested = False
                logger.warning_once(
                    'fused_log_probs falls back to materialized logits under overlap_param_gather / '
                    'Megatron-FSDP: the output-layer forward hook that gathers its parameters is bypassed')
        _fused_target_cache = {}

        def post_loss_function(output_tensor,
                               inputs,
                               logps,
                               unpacked_logits=None,
                               entropies=None,
                               embeddings=None,
                               hidden_output=False):
            mb_idx = _mb_counter[0]
            _mb_counter[0] += 1
            current_kwargs = loss_extra_kwargs_per_mb[mb_idx % len(loss_extra_kwargs_per_mb)]
            vocab_parallel_loss = False
            decision_outputs = inputs.pop('decision_outputs', None)
            if decision_outputs is not None:
                # The decision readout replaced the whole output: per-question logits plus the
                # option_mask / kinds / counts fields its loss and metric consume.
                outputs = ModelOutput(**decision_outputs)
                outputs['logps'] = logps
            elif embeddings is not None:
                outputs = ModelOutput(embeddings=embeddings)
            else:
                if hidden_output:
                    logits = None
                else:
                    logits = unpacked_logits if unpacked_logits is not None else output_tensor
                    vocab_parallel_loss = (
                        compute_loss and unpacked_logits is None and cp_size == 1 and tp_size > 1
                        and getattr(loss_instance, 'accepts_vocab_parallel_logits', False))
                    if compute_loss and unpacked_logits is None and getattr(loss_instance, 'requires_full_vocab_logits',
                                                                            False) and not vocab_parallel_loss:
                        logits = _gather_vocab_parallel(logits)
                if getattr(loss_instance, 'require_values', False):
                    # The value task: per-token V(s_t) rides the logits channel internally, but its
                    # loss reads it as 'values' (same key mapping as the transformers backend).
                    outputs = ModelOutput(values=logits, logps=logps)
                else:
                    outputs = ModelOutput(logits=logits, logps=logps)
                if entropies is not None:
                    outputs['entropies'] = entropies
            if not compute_loss:
                # Empty-loss probes still use the common task-output reporting path.
                zero = torch.zeros((), device=Platform.get_local_device(), dtype=torch.float32)
                result = {'loss': zero, 'num_tokens': zero.clone()}
            else:
                if vocab_parallel_loss:
                    current_kwargs = {**current_kwargs, '_vocab_parallel_logits': True}
                current_kwargs = materialize_transport_kwargs(current_kwargs, outputs, inputs)
                result = loss_instance(inputs, outputs, **current_kwargs)
            # The value task's readout rides 'values' (see above); report it on the logits
            # channel so callers keep one key for "the model's per-position scores".
            reported_logits = (outputs.get('logits', outputs.get('values')) if return_logits else None)
            if unpacked_logits is not None:
                outputs.pop('logits', None)
                if 'values' in outputs:
                    outputs.pop('values', None)
                del unpacked_logits
            losses = result['loss']
            counts = result['num_tokens']
            reported_loss = None
            if micro_batch_scales is not None:
                scale = micro_batch_scales[mb_idx]
                reported_loss = losses * scale
                if not forward_only:
                    losses = losses * (num_microbatches * scale)
            reporting_num_tokens = counts
            if compute_loss:
                # A tensor count must not be read on the host here: bool(cuda_tensor) would sync
                # before the backward schedule. clamp keeps the >=1 denominator contract in device.
                if torch.is_tensor(counts):
                    counts = counts.clamp(min=1)
                elif not counts:
                    # Later gathered: SUM loss -> global_num_tokens; PER-TOKEN-MEAN loss ->
                    # gradient_accumulation_steps * world_size; grad is divided by the gathered value.
                    counts = torch.tensor(1, device=losses.device)
            # Transactional pre-scales by 1/global_normalizer and skips the finalize token division, so
            # the cp compensation that pairs with that division must be skipped here as well.
            reduced = self.strategy.reduce_loss(losses, counts, reported_logits, logps, compensate_cp=not transactional)
            if reported_loss is not None:
                reduced[2]['loss'] = reported_loss.detach().clone()
            # Report the ORIGINAL num_tokens (0 for MEAN-contract losses) so the aggregator averages;
            # the clamped counts feed only the backward denominator (>=1). SUM contract unchanged.
            reduced[2]['num_tokens'] = torch.as_tensor(reporting_num_tokens).to(torch.int64)
            if decision_outputs is not None:
                # The decision metric reads the readout's non-logits fields (option_mask / kinds /
                # counts) off the returned outputs; channel them through the extras dict.
                for key in ('option_mask', 'kinds', 'counts'):
                    value = outputs.get(key)
                    if value is not None:
                        reduced[2][key] = value.detach()
            if embeddings is not None:
                reduced[2]['embeddings'] = embeddings.detach()
            if result.get('channel_loss') is not None:
                # The one entry this boundary does not detach itself: a channel's stats are a dict
                # of tensors, and they ride the return to the metric like the entries above.
                reduced[2]['channel_loss'] = self._detach_outputs(result['channel_loss'])
            return reduced

        # Define forward step function for Megatron
        # forward_step_func(data_iterator, model) -> (output_tensor, partial(loss_func))
        def forward_step_func(data_iterator, model):
            batch = next(data_iterator)
            labels = batch.pop('labels', None)
            loss_scale = batch.pop('loss_scale', None)
            channel = batch.pop('channel', None)
            # Not a model argument; restored below so the loss can read it.
            completion_mask = batch.pop('completion_mask', None)
            # The whole-model routing to replay (R3, delivered by the sampler): popped so it never
            # reaches model(**model_kwargs); the replay dance below slices it to the local shard.
            routed_experts_mb = batch.pop('routed_experts', None)
            # Per-token mask selecting which tokens replay vs recompute natively; not a model argument.
            replay_mask_mb = batch.pop('replay_mask', None)
            # Decision readout metadata is model payload for the loss-side head, not an mcore
            # forward argument -- popped so model(**model_kwargs) never sees it.
            decision_meta = batch.pop('decision_meta', None)
            model_kwargs = batch
            if feed_mtp:
                # megatron takes the MTP response boundary from ``loss_mask`` (popped above).
                mtp_loss_mask = self._mtp.loss_mask(completion_mask, labels)
                if mtp_loss_mask is not None:
                    model_kwargs = dict(batch)
                    model_kwargs['loss_mask'] = mtp_loss_mask
                    self._mtp.fed = True
            unwrapped_model = self.strategy.unwrap_model([model])[0]
            is_last_pp = mpu.is_pipeline_last_stage(False, unwrapped_model.vp_stage)
            model_kwargs = _project_backbone_kwargs(unwrapped_model, model_kwargs)
            wrapper_overlap = bool(getattr(getattr(model, 'ddp_config', None), 'overlap_param_gather', False))
            if fused_requested and wrapper_overlap:
                logger.warning_once('fused_log_probs falls back to materialized logits under overlap_param_gather: the '
                                    'output-layer forward hook that gathers its parameters is bypassed')
            fused_ctx = None
            if fused_requested and labels is not None and is_last_pp and not wrapper_overlap:
                cache_key = id(unwrapped_model)
                if cache_key not in _fused_target_cache:
                    target, reason = _resolve_megatron_fused_logps_target(unwrapped_model)
                    _fused_target_cache[cache_key] = (target, reason)
                    if target is None and reason is not None:
                        logger.warning_once('fused_log_probs falls back to materialized logits for %s: %s',
                                            type(unwrapped_model).__name__, reason)
                resolved_target, _ = _fused_target_cache[cache_key]
                if resolved_target is not None:
                    from mcore_bridge.model.hybrid_model import HybridModel as BridgeHybridModel

                    from twinkle.model.fused_log_probs import LMHeadContext, hidden_states_output_processor
                    fused_ctx = LMHeadContext()
                    model_kwargs = dict(model_kwargs)
                    # GPTModel derives MTP targets from a loss_mask-only pass; drop it on fused
                    # non-MTP forwards so a stray field cannot trigger MTP and bypass the hook.
                    model_kwargs.pop('loss_mask', None)
                    if isinstance(resolved_target, BridgeHybridModel) and getattr(resolved_target.config,
                                                                                  'mtp_num_layers', 0):
                        # Upstream HybridModel defaults compute_mtp_loss=True even when twinkle does not feed
                        # MTP (forward_only scoring, frozen heads, or a disable_lora base pass).
                        model_kwargs['compute_mtp_loss'] = False
                    model_kwargs['output_processor'] = hidden_states_output_processor
                    model_kwargs['output_processor_context'] = fused_ctx
            rr.pre_mb(unwrapped_model, batch, routed_experts_mb, replay_mask_mb)
            if disable_lora and isinstance(unwrapped_model, PeftModel):
                with unwrapped_model.disable_adapter():
                    output_tensor = model(**model_kwargs)
            else:
                output_tensor = model(**model_kwargs)
            rr.post_mb(unwrapped_model, batch)

            batch['labels'] = labels
            if loss_scale is not None:
                batch['loss_scale'] = loss_scale
            if channel is not None:
                batch['channel'] = channel
            if completion_mask is not None:
                batch['completion_mask'] = completion_mask
            logps = None
            unpacked_logits = None
            entropies = None
            embeddings = None
            _loss_instance = loss_instance
            spec = get_task_spec(task)
            # Readout-family dispatch runs ahead of the legacy per-task branches: the row's
            # readout kinds + the model's own components decide, never the task name alone.
            spec_obj = get_task_spec_obj(task) if spec.readout else None
            try:
                if task == 'embedding':
                    # MegatronEmbeddingPatch already pooled output to [n_seqs, hidden] on last PP stage.
                    if is_last_pp:
                        embeddings = output_tensor
                elif spec_obj is not None and spec_obj.carries_task_head(unwrapped_model):
                    # ATTACHED head (single / per-adapter / multi-LoRA slot): resolves PER CALL and the
                    # head call stays inside forward_step_func so mcore's backward covers its parameters.
                    if is_last_pp:
                        head = spec_obj.head_for(unwrapped_model, adapter_name)
                        if head.needs_lm_logits:
                            # Decision verbalizer heads: slice each record's last valid token from the
                            # vocab-parallel logits and all-gather the vocab axis (whole-vocab log-softmax).
                            if decision_meta is None:
                                raise ValueError(
                                    f'task {task!r} requires decision_meta in the batch (staged by its template '
                                    '_encode / collate); got none.')
                            output_tensor, _last_idx, _is_packed = _last_valid_positions(
                                processor, batch, output_tensor)
                            _record_index = torch.as_tensor([int(r) for r in decision_meta['record_index']],
                                                            dtype=torch.long,
                                                            device=output_tensor.device)
                            _cols = _last_idx[_record_index]
                            readout = (output_tensor[0,
                                                     _cols] if _is_packed else output_tensor[_record_index,
                                                                                             _cols])  # [total_q, V/TP]
                            readout_logits = _gather_vocab_parallel(readout)  # [total_q, V]
                            scoring = head.forward_readout(readout_logits, decision_meta)
                            # The readout replaces the whole output: per-question logits plus option_mask /
                            # kinds / counts; post_loss_function picks them up off the batch.
                            batch['decision_outputs'] = {
                                'logits': scoring.logits,
                                'option_mask': scoring.option_mask,
                                'kinds': scoring.kinds,
                                'counts': scoring.counts,
                            }
                            output_tensor = scoring.logits
                        elif task == 'decision':
                            # Hidden-state decision families (Clef / Laya ...): transformers-only
                            # loaders; no megatron readout for them.
                            raise NotImplementedError(
                                f'task {task!r} on the megatron backend only supports lm-logits heads '
                                '(needs_lm_logits); hidden-state readout awaits hidden-state exposure.')
                        elif task == 'value':
                            # Standard hidden heads: the output layer is identity, so the tensor is last
                            # hidden states [b, s, h]; value: per-token V(s_t), masked by PPOValueLoss.
                            if labels is not None:
                                _packed = batch.get('packed_seq_params')
                                cu_seqlens_q = getattr(_packed, 'cu_seqlens_q', None) if _packed is not None else None
                                per_token = head(output_tensor, None, None)
                                if per_token.dim() == 3 and per_token.shape[-1] == 1:
                                    per_token = per_token.squeeze(-1)
                                per_token = processor.postprocess_tensor_cp(per_token, cu_seqlens=cu_seqlens_q)
                                unpacked_logits = per_token
                        else:
                            # seq_cls / reranker: pool the last valid token per sequence and let the head
                            # score those rows; the pool runs regardless of labels (preference rows have none).
                            output_tensor, _last_idx, _is_packed = _last_valid_positions(
                                processor, batch, output_tensor)
                            if not _is_packed:
                                rows = output_tensor[torch.arange(output_tensor.shape[0], device=output_tensor.device),
                                                     _last_idx]
                            else:
                                # Packed: one row [1, total, h]; each segment ends at its last token.
                                rows = output_tensor[0, _last_idx]
                            unpacked_logits = head(rows, None, None)
                elif task == 'decision' and is_last_pp:
                    # A decision model without any head: the task_forward families are
                    # transformers-only, so this has exactly one resolution -- the loud raise.
                    spec_obj.head_for(unwrapped_model, adapter_name)
                elif task in ('seq_cls', 'reranker', 'generative_reranker'):
                    # Legacy path: mcore-bridge emits per-token head output; pool the last valid token
                    # per sequence here (transformers does this inside *ForSequenceClassification).
                    if is_last_pp:
                        output_tensor, _last_idx, _is_packed = _last_valid_positions(processor, batch, output_tensor)
                        if not _is_packed:
                            unpacked_logits = output_tensor[
                                torch.arange(output_tensor.shape[0], device=output_tensor.device), _last_idx]
                        else:
                            # Packed: one row [1, total, C]; each segment ends at its last token.
                            unpacked_logits = output_tensor[0, _last_idx]
                        if task == 'generative_reranker':
                            unpacked_logits = _gather_vocab_parallel(unpacked_logits)
                            unpacked_logits = _generative_reranker_score(unpacked_logits,
                                                                         self.optimizer_group[adapter_name].template)
                elif task == 'value':
                    # Legacy PPO critic over the bridge-built head: keep per-token V(s_t) on the logits
                    # channel; the token-level tail below restores sequence rows before PPOValueLoss.
                    if is_last_pp and labels is not None:
                        _packed = batch.get('packed_seq_params')
                        cu_seqlens_q = getattr(_packed, 'cu_seqlens_q', None) if _packed is not None else None
                        output_tensor = processor.postprocess_tensor_cp(output_tensor, cu_seqlens=cu_seqlens_q)
                        # [b, s, 1] -> [b, s] (num_labels=1); already per-token, no pooling.
                        unpacked_logits = output_tensor.squeeze(-1) if output_tensor.dim() == 3 else output_tensor
                elif labels is not None and is_last_pp:
                    # The loss's require_* flags stay primary; an explicit output_fields request
                    # (logps/entropies) widens the derivation gates for score-only callers.
                    _loss_require_logps = getattr(_loss_instance, 'require_logps', True) or 'logps' in output_fields
                    _loss_require_entropy = (
                        getattr(_loss_instance, 'require_entropy', False) or 'entropies' in output_fields)
                    _packed = batch.get('packed_seq_params')
                    cu_seqlens_q = getattr(_packed, 'cu_seqlens_q', None) if _packed is not None else None
                    if _loss_require_logps:
                        if fused_ctx is not None:
                            logps, entropies = _fused_megatron_logps(output_tensor, labels, fused_ctx, temperature,
                                                                     _loss_require_entropy)
                        else:
                            logps, entropies = token_logps_from_logits(
                                output_tensor, labels, temperature, return_entropy=_loss_require_entropy)
                        # Reconstruct full-length tensors from CP-split shards
                        logps = processor.postprocess_tensor_cp(logps, cu_seqlens=cu_seqlens_q)
                        if entropies is not None:
                            entropies = processor.postprocess_tensor_cp(entropies, cu_seqlens=cu_seqlens_q)
                if labels is not None and is_last_pp and spec.token_level_labels:
                    # All token-level tasks restore the same label/output frame before loss:
                    # vocabulary logps and critic values must share the packed sequence boundaries.
                    _packed = batch.get('packed_seq_params')
                    cu_seqlens_q = getattr(_packed, 'cu_seqlens_q', None) if _packed is not None else None
                    batch['labels'] = processor.postprocess_tensor_cp(labels, cu_seqlens=cu_seqlens_q)
                    if loss_scale is not None:
                        batch['loss_scale'] = processor.postprocess_tensor_cp(loss_scale, cu_seqlens=cu_seqlens_q)
                    if completion_mask is not None:
                        batch['completion_mask'] = processor.postprocess_tensor_cp(
                            completion_mask, cu_seqlens=cu_seqlens_q)
                    if 'position_ids' in batch:
                        pos = batch['position_ids']
                        if pos.dim() == 3:
                            pos = pos[0]  # [2/3, 1, seq] -> [1, seq]
                        batch['position_ids'] = processor.postprocess_tensor_cp(pos, cu_seqlens=cu_seqlens_q)
                    _outputs = {'logps': logps}
                    if entropies is not None:
                        _outputs['entropies'] = entropies
                    keep_vocab_parallel_for_loss = (not forward_only and cp_size == 1 and tp_size > 1
                                                    and not return_logits and 'logits' not in output_fields
                                                    and getattr(_loss_instance, 'accepts_vocab_parallel_logits', False))
                    if unpacked_logits is not None:
                        _outputs['logits'] = unpacked_logits
                    elif (getattr(_loss_instance, 'require_logits', False)
                          or 'logits' in output_fields) and not keep_vocab_parallel_for_loss:
                        # Logit readers (score centering, SDAR) need the full sequence, like logps above.
                        logits_tensor = processor.postprocess_tensor_cp(output_tensor, cu_seqlens=cu_seqlens_q)
                        _outputs['logits'] = logits_tensor if keep_logits_on_device else _gather_vocab_parallel(
                            logits_tensor)
                    # Token-level losses that accept packed layout skip the per-sequence split;
                    # public outputs and losses that index sequences still need unpacked tensors.
                    keep_packed = (not forward_only and not return_outputs and not return_logits and not output_fields
                                   and getattr(_loss_instance, 'accepts_packed_sequences', False))
                    if not keep_packed:
                        batch, _outputs = processor.unpack_packed_sequences(batch, _outputs, task=task)
                    logps = _outputs.get('logps')
                    entropies = _outputs.get('entropies')
                    unpacked_logits = _outputs.get('logits')
            except Exception as e:
                # Log the rank-attributed failure, then re-raise: swallowing it would let this DP rank
                # skip the PP collectives while the others wait.
                logger.warning('[nccl_safe_megatron] forward_step_func data processing error on rank: '
                               '%s: %s',
                               type(e).__name__, e)
                raise
            return output_tensor, partial(
                post_loss_function,
                inputs=batch,
                logps=logps,
                unpacked_logits=unpacked_logits,
                entropies=entropies,
                embeddings=embeddings,
                hidden_output=fused_ctx is not None,
            )

        # Megatron's forward-backward function selects the schedule by PP config:
        # PP > 1 pipelining (interleaved with VPP); PP = 1 no_pipelining.
        forward_backward_func = get_forward_backward_func()
        vpp_size = self.device_mesh.vpp_size
        if vpp_size in (0, 1):
            vpp_size = None

        micro_batch_size = inputs[0]['input_ids'].shape[0]
        if vpp_size is None:
            data_iter = iter(inputs)
        else:
            # The interleaved schedule advances one iterator per (chunk, micro-batch); dicts must be
            # INDEPENDENT per chunk because forward_step_func pops fields destructively.
            data_iter = [iter([dict(b) for b in inputs]) for _ in range(vpp_size)]

        optimizer_config.accumulate_metrics(is_training=not forward_only)

        # Run forward-backward with Megatron's scheduler; the gradient-hook surgery for a
        # transactional / deferred-finalize pass is owned by the strategy.
        rr.arm()
        with contextlib.ExitStack() as training_scope:
            with self.strategy.transactional_grad_schedule(
                    self.model,
                    forward_only=forward_only,
                    transactional=transactional,
                    loss_weight=loss_weight,
                    finalize_gradients=finalize_gradients,
                    completing_pending=completing_pending,
                    global_normalizer=global_normalizer,
                    **kwargs):
                with get_task_spec_obj(task).megatron_context(self.strategy.unwrap_model(self.model)):
                    # Eval builds no graph: without no_grad every logps/reference/teacher forward retains
                    # the whole logits chain for a backward that never comes.
                    with (torch.no_grad() if forward_only else contextlib.nullcontext()):
                        if not forward_only:
                            self._before_backward_schedule(optimizer_config)
                        # The scope covers eval as well: the same collectives run here, and a failure inside
                        # them can leave other ranks blocked. It stays open through the PP broadcast.
                        training_scope.enter_context(self._distributed_training_scope())
                        losses = forward_backward_func(
                            forward_step_func=forward_step_func,
                            data_iterator=data_iter,
                            model=self.model,
                            num_microbatches=len(inputs),
                            seq_length=seq_length,
                            micro_batch_size=micro_batch_size,
                            forward_only=forward_only,
                        )

            # Extract loss from results (only last PP stage returns non-empty)
            loss = torch.zeros((), dtype=torch.float32, device=Platform.get_local_device())
            logits = []
            logps = []
            embedding_batches = []
            option_masks = []
            decision_kinds = []
            decision_counts = []
            channel_loss = {}
            count = 0
            n_loss_entries = 0
            if losses:
                for loss_dict in losses:
                    if isinstance(loss_dict, dict):
                        if 'loss' in loss_dict:
                            loss += loss_dict['loss']
                            n_loss_entries += 1
                        if loss_dict.get('logits') is not None:
                            logits.append(loss_dict['logits'])
                        if loss_dict.get('logps') is not None:
                            logps.append(loss_dict['logps'])
                        if loss_dict.get('embeddings') is not None:
                            embedding_batches.append(loss_dict['embeddings'])
                        if loss_dict.get('option_mask') is not None:
                            option_masks.append(loss_dict['option_mask'])
                        if loss_dict.get('kinds') is not None:
                            decision_kinds.append(loss_dict['kinds'])
                        if loss_dict.get('counts') is not None:
                            decision_counts.append(loss_dict['counts'])
                        if 'num_tokens' in loss_dict:
                            count += loss_dict['num_tokens']
                        for channel, stats in loss_dict.get('channel_loss', {}).items():
                            if channel in channel_loss:
                                channel_loss[channel] = channel_loss[channel] + stats
                            else:
                                channel_loss[channel] = stats
                    elif isinstance(loss_dict, torch.Tensor):
                        raise ValueError('Expected loss dict, got tensor')
            if micro_batch_scales is None and n_loss_entries > 1 and not count:
                # MEAN-contract losses (no num_tokens): average per-microbatch losses, never sum (a sum
                # scales with num_microbatches). SUM-contract losses must NOT be averaged: LossMetric divides once.
                loss = loss / n_loss_entries

            # Report the LOCAL token-sum and denominator: LossMetric's sum branch divides once and its
            # dp_group gather does the DP reduction; mcore normalizes the backward tensor itself.
            num_tokens = count

            # PP > 1: broadcast loss/count from the last stage so every PP rank reports consistently
            # (calculate_metric collects 'last_pp_first').
            if mpu.get_pipeline_model_parallel_world_size() > 1:
                src_rank = mpu.get_pipeline_model_parallel_last_rank()
                pp_group = mpu.get_pipeline_model_parallel_group()
                loss_f = loss.detach().float() if isinstance(loss, torch.Tensor) else torch.tensor(
                    float(loss), device=Platform.get_local_device())
                count_f = torch.as_tensor(float(num_tokens), device=loss_f.device, dtype=torch.float32)
                # One broadcast carries both scalars so the collective count stays identical on all stages.
                packed = torch.stack([loss_f, count_f])
                torch.distributed.broadcast(packed, src=src_rank, group=pp_group)
                loss = packed[0]
                num_tokens = packed[1]

            if not forward_only and finalize_gradients:
                optimizer_config.cur_step += 1

            if logps and not self.variable_seq_lengths:
                logps = torch.cat(logps, dim=0)
            elif not logps:
                logps = None
            if logits:
                if forward_only and task == 'decision' and return_logits:
                    logits = pad_and_stack_tensors(logits, pad_value=0)
                elif not self.variable_seq_lengths:
                    logits = torch.cat(logits, dim=0)
                elif not get_task_spec(task).token_level_labels:
                    # Pooled tasks: per-sample outputs carry no sequence axis -- pad-and-stack instead of
                    # cat (decision's option width differs per micro-batch; constant widths pad no-op).
                    logits = pad_and_stack_tensors(logits, pad_value=0)
            if transactional:
                dp_world_size = self.device_mesh._get_dp_fsdp_world_size()
                loss = loss * (float(loss_weight) * dp_world_size / global_normalizer.clamp(min=1))
                num_tokens = 0
            elif not forward_only and loss_weight != 1.0:
                loss = loss * float(loss_weight)
            defer_loss_sync = not forward_only and not transactional and not return_outputs
            if not defer_loss_sync:
                if isinstance(loss, torch.Tensor):
                    loss = loss.detach().float().item()
                if isinstance(num_tokens, torch.Tensor):
                    num_tokens = num_tokens.detach().float().item()
            if not return_logits or (isinstance(logits, list) and not logits):
                logits = None
            inputs = processor.unpack_inputs(inputs, task=task)
            model_output = ModelOutput(logits=logits, loss=loss, logps=logps, num_tokens=num_tokens)
            if task == 'value' and logits is not None:
                # The value readout rides the logits channel internally; expose it on 'values' too
                # (the transformers backend's key). The legacy logits key stays for old callers.
                model_output['values'] = model_output['logits']
            if embedding_batches:
                model_output['embeddings'] = torch.cat(embedding_batches, dim=0)
            if option_masks:
                # Pad to the logits' option width: False (=0) marks the padded non-options, exactly
                # the mask semantics the decision metric applies.
                model_output['option_mask'] = pad_and_stack_tensors(option_masks, pad_value=0)
            if decision_kinds:
                model_output['kinds'] = torch.cat(decision_kinds, dim=0)
            if decision_counts:
                model_output['counts'] = torch.cat(decision_counts, dim=0)
            if channel_loss:
                model_output['channel_loss'] = channel_loss
            # R2 RECORD: hand the captured whole-model routing back to the driver (symmetric with
            # TransformersModel.forward's return_outputs['routed_experts']).
            rr.finish(model_output, unwrapped_model.config, num_microbatches, vpp_size, router_replay_manual_cleanup)
            # Mirror TransformersModel._finalize_forward_outputs: record which status this
            # forward populated, so a later calculate_loss reads the right one.
            optimizer_config.last_forward_training = not forward_only
            if forward_only:
                optimizer_config.eval_status.inputs = inputs
                optimizer_config.eval_status.outputs = model_output
                optimizer_config.eval_status.forward_kwargs = kwargs
                if output_frame == 'response':
                    # The public return copy only; eval_status.outputs keeps the full-length tensors.
                    model_output = self._project_response_output(
                        model_output,
                        inputs,
                        response_rows,
                        optimizer_config,
                        keep_logits_on_device=keep_logits_on_device)
                # Under PP > 1 only the last stage produces the payload channels and only its return is
                # collected; the other stages' empty outputs have no reader.
                if output_fields and mpu.is_pipeline_last_stage():
                    for field in output_fields:
                        if model_output.get(field) is None:
                            raise ValueError(f'output_fields requested {field!r} but this forward produced none')
            else:
                status = optimizer_config.train_status
                status.inputs = inputs
                status.outputs = model_output
                status.forward_kwargs = {**kwargs, '_metric_loss_key': loss_key}
                status.loss_reduction = 'mean' if transactional else getattr(loss_instance, 'reduction', 'mean')
                if transactional:
                    metric_step = optimizer_config.cur_step - 1 if finalize_gradients else optimizer_config.cur_step
                    optimizer_config.accumulate_metrics(True, include_default=False, metric_step=metric_step)
                    status.inputs = None
                    status.outputs = None
                    total_loss = optimizer_config.record_transaction_loss(
                        model_output.get('loss', 0.0), finalize_gradients)
                    if finalize_gradients:
                        status.inputs = {}
                        status.outputs = ModelOutput(loss=total_loss)
                        status.forward_kwargs = {}
                        status.loss_reduction = 'mean'
                        return ModelOutput(loss=total_loss)
                if not return_outputs:
                    return ModelOutput()
            return model_output

    @remote_function(dispatch='all')
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type: int = 2, **kwargs):
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        self.optimizer_group[adapter_name].require_finalized('clip gradients')
        # Megatron optimizer will cover this function.
        return 0

    @remote_function(dispatch='all')
    def step(self, **kwargs):
        """Optimizer step (dispatch='all' so every worker executes it). For non-DDP models
        (e.g. PEFT/LoRA) gradients are NOT synchronized across DP ranks; each replica trains
        independently on its own data."""
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('step the optimizer')

        if not optimizer_config.do_grad_sync(kwargs.pop('gradient_accumulation_steps', None)):
            return

        optimizer = optimizer_config.optimizer
        assert optimizer is not None, 'Set optimizer correctly before stepping'
        # Megatron optimizer step() returns (success, grad_norm, num_zeros)

        optim_params = kwargs.pop('optim_params', {})
        if optim_params:
            for group in optimizer.param_groups:
                group['lr'] = optim_params['lr']
                if group['weight_decay'] > 0.0 and optim_params.get('weight_decay', None) is not None:
                    group['weight_decay'] = optim_params['weight_decay']
                if optim_params.get('eps') is not None:
                    group['eps'] = optim_params['eps']
                if optim_params.get('betas') is not None:
                    group['betas'] = optim_params['betas']

        success, grad_norm, num_zeros = optimizer.step()
        # Store grad_norm for later retrieval
        if grad_norm is not None:
            grad_norm = grad_norm.item() if hasattr(grad_norm, 'item') else grad_norm
        # A step that produced no norm must stay None: LossMetric treats a measured 0.0 as "an update
        # that contributed nothing", which has the opposite remedy from "no norm was reported".
        optimizer_config._last_grad_norm = float(grad_norm) if grad_norm is not None else None
        optimizer_config._last_step_success = success

    def _is_model_ddp_wrapped(self) -> bool:
        """Check if model is wrapped with DDP.

        Returns:
            True if model is wrapped with DDP (either Megatron DDP, LoRA DDP, or PyTorch DDP).
        """
        from megatron.core.distributed import DistributedDataParallel as MegatronDDP
        from torch.nn.parallel import DistributedDataParallel as TorchDDP
        return isinstance(self.model[0], (MegatronDDP, TorchDDP))

    @remote_function(dispatch='all')
    def zero_grad(self, **kwargs):
        """Zero gradients. For DDP-wrapped models the gradient buffer is ALWAYS zeroed (the
        schedule tracks accumulation through it); do_grad_sync only gates optimizer.zero_grad()."""
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('zero gradients')

        # For DDP-wrapped models ALWAYS zero the gradient buffer: Megatron's forward_backward_func
        # tracks gradient accumulation through it (zero_grad_buffer lives on each chunk).
        if self._is_model_ddp_wrapped():
            for model_chunk in self.model:
                if hasattr(model_chunk, 'zero_grad_buffer'):
                    model_chunk.zero_grad_buffer()

        if not optimizer_config.do_grad_sync(kwargs.pop('gradient_accumulation_steps', None)):
            return

        optimizer = optimizer_config.optimizer
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

    @remote_function()
    def lr_step(self, **kwargs):
        """Learning rate scheduler step.

        Args:
            **kwargs: Additional arguments.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('step the learning-rate scheduler')

        if not optimizer_config.do_grad_sync(kwargs.pop('gradient_accumulation_steps', None)):
            return

        lr_scheduler = optimizer_config.lr_scheduler
        if lr_scheduler is not None:
            # Megatron's OptimizerParamScheduler.step() requires increment argument
            increment = kwargs.pop('increment', 1)
            lr_scheduler.step(increment=increment)

    @remote_function(dispatch='all')
    def set_loss(self, loss_cls: Union[Loss, Type[Loss], str, Callable[[InputFeature, ModelOutput, ...], torch.Tensor]],
                 **kwargs):
        """Register a loss used by Megatron's scheduler-side loss callback.

        Args:
            loss_cls: Loss class, instance, or registered name.
            **kwargs: Constructor arguments plus optional ``loss_key`` and ``adapter_name``.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        loss_key = kwargs.pop('loss_key', None)
        optimizer_config = self.optimizer_group[adapter_name]
        loss = construct_class(loss_cls, Loss, twinkle.loss, **kwargs)
        # Gather over the DP group, not WORLD: under PP the loss runs only on the last
        # pipeline stage, so a WORLD-group all-gather would deadlock on earlier-stage ranks.
        if getattr(loss, 'process_group', None) is None and getattr(optimizer_config, '_dp_group', None) is not None:
            loss.process_group = optimizer_config._dp_group
        optimizer_config.set_loss(loss, loss_key=loss_key)

    @remote_function(dispatch='all')
    def empty_cache(self, **kwargs):
        """Release the caching allocator's unused blocks on every worker; backend-agnostic
        through torch_util, mirrors TransformersModel.empty_cache."""
        torch_util.empty_cache()

    @remote_function()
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

    @remote_function(dispatch='all')
    def set_optimizer(self, optimizer_cls: Union[Optimizer, Type[Optimizer], str], **kwargs):
        """Set optimizer.

        Args:
            optimizer_cls: Optimizer class or string name.
                - 'AdamW': Adam with decoupled weight decay.
                - 'MegatronOptimizer', 'default', 'Adam': use the existing Megatron optimizer configuration.
            **kwargs: Additional arguments.
                Learning rate, weight decay and other Megatron optimizer settings.
        """
        if optimizer_cls and optimizer_cls not in ('MegatronOptimizer', 'default', 'Adam', 'AdamW'):
            raise NotImplementedError(f'Unsupported optimizer: {optimizer_cls}. Use AdamW or MegatronOptimizer.')
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        if optimizer_cls == 'AdamW':
            if kwargs.pop('optimizer', 'adam') != 'adam' or not kwargs.pop('decoupled_weight_decay', True):
                raise ValueError('AdamW requires the Megatron Adam optimizer with decoupled weight decay.')
            kwargs['decoupled_weight_decay'] = True
            for public_key, native_keys in (('betas', ('adam_beta1', 'adam_beta2')), ('eps', ('adam_eps', ))):
                if public_key in kwargs:
                    if any(key in kwargs for key in native_keys):
                        raise ValueError(f'{public_key} conflicts with {native_keys}.')
                    value = kwargs.pop(public_key)
                    values = value if public_key == 'betas' else (value, )
                    kwargs.update(zip(native_keys, values, strict=True))
        if not self._model_wrapped:
            self.model = self.strategy.wrap_model(self.model)
            self._model_wrapped = True

        # Dtypes may arrive as NAME strings (remote kwargs cross HTTP as JSON); normalize names back
        # to dtypes so local and remote callers share one spelling ('float32' == torch.float32).
        for dtype_key in ('params_dtype', 'main_grads_dtype', 'main_params_dtype', 'exp_avg_dtype', 'exp_avg_sq_dtype'):
            dtype_value = kwargs.get(dtype_key)
            if isinstance(dtype_value, str):
                kwargs[dtype_key] = getattr(torch, dtype_value)

        optimizer_config.optimizer = self._create_megatron_optimizer(**kwargs)

    @remote_function(collect='last_pp_first', lazy_collect=False)
    @timed
    def calculate_metric(self, is_training, **kwargs):
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.require_finalized('calculate metrics')
        metrics = optimizer_config.calculate_metrics(is_training)
        if is_training:
            metrics = {**metrics, **self.pop_mtp_metrics()}
        return metrics

    def _create_megatron_optimizer(self, **kwargs):
        """Create Megatron's distributed optimizer (shards optimizer state across DP replicas).

        Args:
            **kwargs: Optimizer configuration options (lr, weight_decay, use_distributed_optimizer,
                clip_grad, bf16/fp16, adam_* ...).
                - config_overrides: Optional mcore ``{ParamKey: ParamGroupOverride}`` mapping for
                    per-parameter-group overrides (e.g. differential LR for vision / aligner params);
                    forwarded verbatim so callers describe their own parameter grouping.
                - param_groups_spec: Backend-neutral ordered grouping rules (per-tower LR, LoRA+);
                    translated into ``config_overrides`` as exclusive ``with_name_predicate`` rules
                    (first-match-wins) layered on top of the standard bias / wd-skip defaults.

        Returns:
            MegatronOptimizer instance.
        """
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

        # Build optimizer config
        lr = kwargs.pop('lr', 1e-4)
        requested = kwargs.pop('use_distributed_optimizer', None)
        attached = bool(getattr(self.model[0].ddp_config, 'use_distributed_optimizer', self.use_distributed_optimizer))
        if requested is not None and bool(requested) != attached:
            raise ValueError(f'use_distributed_optimizer={requested!r} conflicts with the model wrapper '
                             f'(ddp_config.use_distributed_optimizer={attached}): the wrapper already laid out '
                             'gradient buffers for that choice. Pass the flag to the model constructor so the '
                             'DDP wrapper and the optimizer agree.')
        self.use_distributed_optimizer = attached
        # Pop before building OptimizerConfig: these are get_megatron_optimizer args, not config fields.
        config_overrides = kwargs.pop('config_overrides', None)
        param_groups_spec = kwargs.pop('param_groups_spec', None)

        opt_config = OptimizerConfig(
            optimizer=kwargs.pop('optimizer', 'adam'),
            lr=lr,
            min_lr=kwargs.pop('min_lr', 0.0),
            weight_decay=kwargs.pop('weight_decay', 0.01),
            adam_beta1=kwargs.pop('adam_beta1', 0.9),
            adam_beta2=kwargs.pop('adam_beta2', 0.999),
            adam_eps=kwargs.pop('adam_eps', 1e-8),
            clip_grad=kwargs.pop('clip_grad', 1.0),
            bf16=kwargs.pop('bf16', self.mixed_precision == 'bf16'),
            fp16=kwargs.pop('fp16', self.mixed_precision == 'fp16'),
            use_distributed_optimizer=self.use_distributed_optimizer,
            overlap_param_gather=kwargs.pop('overlap_param_gather', False),
            log_num_zeros_in_grad=kwargs.pop('log_num_zeros_in_grad', False),
            **kwargs,
        )

        if param_groups_spec:
            # Layer the spec's rules on top of the standard defaults (bias / length-1 wd skip) --
            # or a caller-supplied config_overrides -- so per-tower / LoRA+ LRs do not drop the skip.
            from megatron.core.optimizer import get_standard_config_overrides

            from twinkle.module.optimizer import build_param_group_overrides, resolve_megatron_tower_prefixes
            base_overrides = config_overrides if config_overrides is not None else get_standard_config_overrides(
                opt_config)
            spec_overrides = build_param_group_overrides(
                param_groups_spec,
                model_chunks=self.model,
                tower_prefixes=resolve_megatron_tower_prefixes(self.model),
                base_lr=opt_config.lr,
                base_min_lr=opt_config.min_lr)
            config_overrides = {**base_overrides, **spec_overrides}

        # Ensure each model chunk has ddp_config attached (required by Megatron optimizer)
        model_chunks = self.model
        for model_chunk in model_chunks:
            assert hasattr(model_chunk, 'ddp_config')
        optimizer = get_megatron_optimizer(
            config=opt_config,
            model_chunks=model_chunks,
            config_overrides=config_overrides,
        )
        _align_distributed_optimizer_param_order(optimizer)
        return optimizer

    def _create_megatron_scheduler(self, optimizer, lr_decay_steps, max_lr=1e-4, **kwargs):
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
        return OptimizerParamScheduler(
            optimizer,
            init_lr=kwargs.pop('init_lr', 0.0),
            max_lr=max_lr,
            min_lr=kwargs.pop('min_lr', 0.0),
            lr_warmup_steps=kwargs.pop('lr_warmup_steps', 0),
            lr_decay_steps=lr_decay_steps,
            lr_decay_style=kwargs.pop('lr_decay_style', 'cosine'),
            start_wd=kwargs.pop('start_wd', 0.01),
            end_wd=kwargs.pop('end_wd', 0.01),
            wd_incr_steps=lr_decay_steps,
            wd_incr_style=kwargs.pop('wd_incr_style', 'constant'),
            **kwargs,
        )

    def _get_trainable_parameters(self, adapter_name: str = _default_adapter_name) -> Dict[str, nn.Parameter]:
        """Get trainable parameters.

        Args:
            adapter_name: Name of adapter.

        Returns:
            Dict mapping parameter names to parameters.
        """
        is_default = adapter_name == _default_adapter_name
        # LoRA deltas plus the fully trained modules_to_save copies; the trailing boundary keeps
        # lora_2 from also selecting lora_20..lora_29.
        pattern = re.compile(rf'\.(?:lora_\w+|modules_to_save)\.{re.escape(adapter_name)}(?:\.|$)')

        params = {}
        model = self.strategy.unwrap_model(self.model)
        for _model in model:
            for name, param in _model.named_parameters():
                if param.requires_grad and (pattern.search(name) or is_default):
                    params[name] = param
        return params

    @remote_function(dispatch='all')
    def set_lr_scheduler(self, scheduler_cls: Union[LRScheduler, Type[LRScheduler], str], **kwargs):
        """Set learning rate scheduler.

        Args:
            scheduler_cls: Scheduler class or string name.
            **kwargs: Additional arguments.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer = optimizer_config.optimizer
        if not scheduler_cls or scheduler_cls in ('OptimizerParamScheduler', 'default'):
            optimizer_config.lr_scheduler = self._create_megatron_scheduler(optimizer, **kwargs)  # noqa
        else:
            raise NotImplementedError(
                f'Unsupported scheduler: {scheduler_cls}, only support OptimizerParamScheduler currently.')

    # No sync: an actor runs calls in submission order; a failed step surfaces through the caller's
    # unread-result check at its next call (_raise_pending_failures in dispatch.py).
    @remote_function(dispatch='all', collect='last_pp_first')
    @timed
    def clip_grad_and_step(self, max_grad_norm: float = 1.0, norm_type=2, return_metrics: bool = False, **kwargs):
        # Capture the lr this update consumes before lr_step advances the schedule.
        adapter_name = kwargs.get('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config._last_lrs = list(optimizer_config._get_lr())
        self.step(**kwargs)
        self.zero_grad(**kwargs)
        self.lr_step(**kwargs)
        if return_metrics:
            return self.calculate_metric(True, **kwargs)

    # lazy_collect=False: a checkpoint write the caller acts on immediately must block until it lands;
    # this does not touch async_save (that offload lives inside the mcore write itself).
    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, timeout=3600)
    @timed
    def save(self,
             name: Optional[str] = None,
             output_dir: Optional[str] = None,
             interval: int = 1,
             save_optimizer: bool = False,
             merge_lora: bool = False,
             **kwargs):
        """Save model checkpoint.

        Always saves HF-format model weights. When ``save_optimizer`` is True,
        additionally saves optimizer / lr_scheduler / RNG state in mcore
        distributed-checkpoint format so that training can be resumed later.

        Args:
            name: Checkpoint name. Defaults to ``'checkpoint-step-{cur_step}'``.
            output_dir: Output directory. Defaults to ``'output'``.
            interval: Save each *interval* steps.
            save_optimizer: If True, save optimizer + lr_scheduler + RNG state
                alongside the HF weights for checkpoint resumption.
            merge_lora: If True, merge LoRA adapters into base weights and save
                the full merged model instead of PEFT adapter format. The merge
                is reversed after saving so training can continue.
            **kwargs: Additional arguments forwarded to the underlying save
                methods (e.g. ``adapter_name``, ``safe_serialization``, and ``max_shard_size``).
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        safe_serialization = kwargs.pop('safe_serialization', True)
        max_shard_size = kwargs.pop('max_shard_size', '5GB')
        save_total_limit = kwargs.pop('save_total_limit', None)
        async_save = kwargs.pop('async_save', False)
        if async_save and save_total_limit is not None:
            # The rolling delete cannot tell whether an in-flight async write has finished, so
            # the two would race on the same directory.
            raise ValueError('async_save is incompatible with save_total_limit: the rotation cannot tell '
                             'whether a background write has completed. Disable one of the two.')
        if not safe_serialization:
            raise NotImplementedError('Megatron HF-format checkpoints require safe_serialization=True.')
        optimizer_config = self.optimizer_group[adapter_name]
        if optimizer_config.cur_step % interval != 0:
            return

        if name is None:
            name = f'checkpoint-step-{optimizer_config.cur_step}'
        if output_dir is None:
            output_dir = 'output'
        checkpoint_dir = os.path.join(output_dir, name)
        lease = self._open_checkpoint(
            output_dir,
            name,
            markers=('trainer_state.json', 'latest_checkpointed_iteration.txt') if save_optimizer else (),
            save_total_limit=save_total_limit)
        checkpoint_dir = lease.path
        with lease:

            is_lora = (optimizer_config.adapter_name != _default_adapter_name)

            if merge_lora and is_lora:
                self._merge_lora_adapters(optimizer_config.adapter_name)
                self._save_hf_format(checkpoint_dir, _default_adapter_name, lease, max_shard_size=max_shard_size)
                lease.run(self._save_tokenizer, checkpoint_dir, adapter_name=adapter_name)
                lease.run(self._save_task_head_checkpoint, checkpoint_dir, adapter_name)
                self._unmerge_lora_adapters()
            else:
                # Unify the attached head into the adapter's modules_to_save keys (local == remote):
                # SeqClsHead under the native head name, decision/custom under scoring_head; a head-less
                # task ({} keys) falls back to the sidecar below.
                head_state = self._task_head_state(adapter_name) if is_lora else {}
                head_adapter_keys, head_module_names = self._task_head_adapter_keys(adapter_name, head_state)
                self._save_hf_format(
                    checkpoint_dir,
                    optimizer_config.adapter_name,
                    lease,
                    max_shard_size=max_shard_size,
                    head_adapter_keys=head_adapter_keys,
                    head_module_names=head_module_names)
                lease.run(self._save_tokenizer, checkpoint_dir, adapter_name=adapter_name)
                if not head_adapter_keys:
                    lease.run(self._save_task_head_checkpoint, checkpoint_dir, adapter_name)

            # Optionally save mcore optimizer state (for training resumption).
            async_request = None
            if save_optimizer:
                async_request = self._save_mcore_optimizer(
                    checkpoint_dir,
                    optimizer_config=optimizer_config,
                    async_save=async_save,
                    **kwargs,
                )
            trainer_state = {
                'checkpoint_version': 1,
                'cur_step': optimizer_config.cur_step,
                'consumed_train_samples': kwargs.get('consumed_train_samples', 0),
                'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
                'component_states': kwargs.get('component_states', {}),
            }
            state_path = os.path.join(checkpoint_dir, 'trainer_state.json')
            if async_request is not None:
                # trainer_state.json + the iteration tracker are what a resume reads, so they ride the
                # async finalize and are written only after every rank's shard write landed.
                def _write_resume_state() -> None:
                    if dist.get_rank() != 0:
                        return
                    dump_trainer_state(trainer_state, state_path, indent=2)
                    with open(os.path.join(checkpoint_dir, 'latest_checkpointed_iteration.txt'), 'w') as f:
                        # frozen trigger-time step, not the live cur_step which training advances before
                        # this deferred finalize runs (async staging race wrote a later iteration).
                        f.write(str(trainer_state['cur_step']))
                    stage_checkpoint_args(output_dir, lease)

                def _finalize_async_checkpoint() -> None:
                    lease.run(_write_resume_state)
                    # Every rank uploads its own staging here (pure file I/O, safe on this
                    # mcore thread); the barrier + marker upload wait for the join's seal.
                    lease.run(lease.flush_files)

                async_request.finalize_fns.append(_finalize_async_checkpoint)
                self._mcore_async_calls_queue().schedule_async_request(async_request)
                # The lease is sealed (barrier + markers + rotation) at the next wait_async_saves,
                # AFTER the mcore queue joined -- the finalize above is what stages the markers.
                self._defer_lease_seal(lease)
                # Join any earlier write that has since completed (mirrors v4's per-step finalize probe).
                self._maybe_finalize_mcore_async_saves()
                return lease.target

            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0 and save_optimizer:
                lease.run(dump_trainer_state, trainer_state, state_path, indent=2)
            # Copy run metadata and rotate only after every component completed: commit flushes this rank's
            # files, its seal orders barrier + markers before rotation; the final barrier guards rotation.
            lease.run(stage_checkpoint_args, output_dir, lease)
            lease.commit()  # this rank's files, then barrier + markers + rotation (local: rotation only)
            if dist.is_initialized():
                dist.barrier()
        return lease.target

    @remote_function(dispatch='all')
    @timed
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        """Load model weights, and optionally optimizer / scheduler / RNG state.

        Args:
            name: Checkpoint name or HuggingFace Hub model id.
            output_dir: Parent directory that contains the checkpoint folder.
                If None **and** ``load_optimizer`` is False, downloads from Hub.
            load_optimizer: If True, restore optimizer, lr_scheduler and RNG state
                from the mcore sub-checkpoint for training resumption.
            **kwargs: Additional arguments (``adapter_name``, ``no_load_optim``,
                ``no_load_rng``, etc.).
        """
        resume = kwargs.pop('load_optimizer', False)
        source = os.path.join(output_dir, name) if output_dir is not None else name
        if is_remote_url(source):
            # An object-store checkpoint: materialize into the local cache before the local probes
            # below would misread the URL as a missing path / hub id -- but only what this load reads.
            # A resume restores the model from the iter_* dist-ckpt shards, never from the HF weights;
            # a weights-only load reads the HF weights, never the shards.
            ignore = ['*.safetensors', '*.safetensors.index.json'] if resume else ['iter_*/*']
            # A resume refuses an incomplete checkpoint before reading anything from it.
            require = ('trainer_state.json', 'latest_checkpointed_iteration.txt') if resume else ()
            checkpoint_dir = to_local(source, require=require, ignore_patterns=ignore)
        elif output_dir is not None:
            checkpoint_dir = source
        elif os.path.exists(name):
            checkpoint_dir = name
        elif not resume:
            # load from hub
            token = kwargs.pop('token', None)
            checkpoint_dir = HubOperation.download_model(name, token=token)
        else:
            checkpoint_dir = os.path.join('output', name)
        checkpoint_dir = to_local(checkpoint_dir)

        adapter_name = kwargs.pop('adapter_name', self._get_default_group())

        if resume:
            self._load_mcore_optimizer(
                checkpoint_dir,
                adapter_name=adapter_name,
                **kwargs,
            )
        else:
            bridge = self.strategy.bridge
            bridge.load_weights(
                self.strategy.unwrap_model(self.model),
                checkpoint_dir,
                peft_format=(adapter_name != _default_adapter_name),
            )
            # A native-head model leaves the unified keys to the bridge (already loaded).
            self._load_task_head(checkpoint_dir, adapter_name)
            optimizer_config = self.optimizer_group.get(adapter_name)
            if optimizer_config is not None and optimizer_config.optimizer is not None:
                self._refresh_optimizer_weights(optimizer_config.optimizer)

        if dist.is_initialized():
            dist.barrier()

    @remote_function(dispatch='all')
    def reload_initial_weights(self, **kwargs):
        """Reload the base model weights from the original model path, used by full-parameter
        server deployments after a tenant releases the (exclusive) model."""
        bridge = self.strategy.bridge
        bridge.load_weights(
            self.strategy.unwrap_model(self.model),
            self._model_path,
            peft_format=False,
        )
        # Drop any leftover gradients from the previous tenant so they cannot
        # leak into the next tenant's first optimizer step.
        if self._is_model_ddp_wrapped():
            for model_chunk in self.model:
                if hasattr(model_chunk, 'zero_grad_buffer'):
                    model_chunk.zero_grad_buffer()
        for _model in self.strategy.unwrap_model(self.model):
            for param in _model.parameters():
                param.grad = None
        if kwargs.get('reset_training_state', False):
            self.optimizer_group = {_default_adapter_name: self._construct_default_optimizer_group()}
            self.optimizer_group[_default_adapter_name].adapter_name = _default_adapter_name
        if dist.is_initialized():
            dist.barrier()

    # lazy_collect=False: the driver consumes the returned training-state dict immediately
    # (loop.resume subscripts state['cur_step']); a lazy callable default would break it.
    # Restore time scales with checkpoint size and storage bandwidth, so the hang guard is configurable
    # (TWINKLE_RESUME_TIMEOUT_S); a large checkpoint over NFS legitimately outlasts a fixed hour.
    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, timeout=resume_timeout_s())
    @timed
    def resume_from_checkpoint(self, checkpoint_dir, *, resume_only_model=False, **kwargs):
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]

        self.load(checkpoint_dir, load_optimizer=not resume_only_model, adapter_name=adapter_name, **kwargs)
        if resume_only_model:
            return {
                'cur_step': 0,
                'consumed_train_samples': 0,
                'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
                'component_states': {},
            }

        # Only the progress file: load() above already read the shards it needs; an unfiltered
        # to_local here re-downloaded the whole remote checkpoint.
        trainer_state_path = os.path.join(
            to_local(checkpoint_dir, require=('trainer_state.json', ), allow_patterns=['trainer_state.json']),
            'trainer_state.json')
        trainer_state = load_trainer_state(trainer_state_path)
        from twinkle.model.base import warn_cumulative_metric_state_not_restored
        warn_cumulative_metric_state_not_restored(optimizer_config, 'megatron')
        result = {
            'cur_step': trainer_state['cur_step'],
            'consumed_train_samples': trainer_state['consumed_train_samples'],
            'gradient_accumulation_steps': trainer_state['gradient_accumulation_steps'],
        }
        if 'component_states' in trainer_state:
            result['component_states'] = trainer_state['component_states']
        return result

    @staticmethod
    def _get_rng_state() -> 'ShardedObject':
        from megatron.core import parallel_state as mpu
        from megatron.core import tensor_parallel
        from megatron.core.dist_checkpointing.mapping import ShardedObject

        rng_state = {
            'random_rng_state': random.getstate(),
            'np_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            # Backend-agnostic device RNG (CUDA / NPU / MPS); key kept as
            # 'cuda_rng_state' for backward compatibility with existing checkpoints.
            'cuda_rng_state': Platform.get_device_rng_state(),
            'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states(),
        }
        rng_state_list = [rng_state]

        pp_rank = mpu.get_pipeline_model_parallel_rank()
        pp_size = mpu.get_pipeline_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        tp_size = mpu.get_tensor_model_parallel_world_size()

        return ShardedObject(
            'rng_state',
            rng_state_list,
            (pp_size, tp_size),
            (pp_rank, tp_rank),
            replica_id=mpu.get_data_parallel_rank(with_context_parallel=True),
        )

    def _refresh_optimizer_weights(self, optimizer) -> None:
        """Make the optimizer's view of the weights match what ``load`` just wrote.

        Under Megatron-FSDP the module parameters ARE the optimizer's fp32 main weights, and the
        bf16 compute weights are refreshed from them after ``optimizer.step()`` only (mcore's
        ``_copy_main_params_to_model_params``): a resumed run would otherwise forward its first
        step through the stale compute weights. Every other layout keeps separate model params,
        which ``reload_model_params`` re-reads.
        """
        if self.strategy.uses_fsdp(self.strategy.ddp_config):
            for model_chunk in optimizer.model_chunks:
                model_chunk.param_and_grad_buffer.copy_main_weights_to_model_weights()
        else:
            optimizer.reload_model_params()

    def _generate_state_dict(
        self,
        model: list,
        optimizer=None,
        opt_param_scheduler=None,
        rng_state=None,
        iteration: Optional[int] = None,
        model_sd_kwargs: Optional[dict] = None,
        optim_sd_kwargs: Optional[dict] = None,
        save_optim: bool = True,
        save_rng: bool = True,
        trainable_only: bool = False,
    ) -> dict:
        model_sd_kwargs = model_sd_kwargs or {}
        optim_sd_kwargs = optim_sd_kwargs or {}

        # Checkpoint keys are bare mcore names: unwrap wrappers at this single seam, using the
        # strategy's version-aware unwrap (mcore's own stops short of the MegatronFSDP inner wrapper).
        model = self.strategy.unwrap_model(model)

        state_dict: dict = {
            'checkpoint_version': 3.0,
        }
        if iteration is not None:
            state_dict['iteration'] = iteration

        # Model sharded state dict
        for i, m in enumerate(model):
            key = 'model' if len(model) == 1 else f'model{i}'
            model_sd = m.sharded_state_dict(**model_sd_kwargs)
            if trainable_only:
                pruned = prune_frozen_sharded_entries(model_sd)
                if not pruned:
                    raise RuntimeError('trainable_only checkpoint pruning removed all model state entries; '
                                       'refusing to write an empty model shard')
                model_sd = pruned
            state_dict[key] = model_sd

        # Optimizer + scheduler
        if save_optim and optimizer is not None:
            state_dict['optimizer'] = optimizer.sharded_state_dict(
                state_dict,
                **optim_sd_kwargs,
            )
            if opt_param_scheduler is not None:
                state_dict['opt_param_scheduler'] = opt_param_scheduler.state_dict()

        # RNG
        if save_rng and rng_state is not None:
            state_dict['rng_state'] = rng_state

        return state_dict

    def _mcore_async_calls_queue(self):
        """The mcore-native async write queue, owned per model instance (no megatron global args)."""
        if self._mcore_async_queue is None:
            try:
                from megatron.core.dist_checkpointing.strategies.async_utils import AsyncCallsQueue
            except ImportError:
                from megatron.core.dist_checkpointing.strategies.nvrx import NVRX_MIN_VERSION, is_nvrx_min_version
                if not is_nvrx_min_version():
                    raise ImportError(
                        f'megatron-core async checkpointing requires nvidia-resiliency-ext>={NVRX_MIN_VERSION}; '
                        'install it to enable async saves.') from None
                from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue
            self._mcore_async_queue = AsyncCallsQueue(persistent=False)
        return self._mcore_async_queue

    def _wait_pending_saves(self) -> None:
        # The mcore queue first: its finalize stages the markers the base join's seal uploads.
        self._maybe_finalize_mcore_async_saves(blocking=True)
        super()._wait_pending_saves()

    def _maybe_finalize_mcore_async_saves(self, blocking: bool = False) -> None:
        """Join completed async shard writes; runs on all ranks (the finalize holds a barrier)."""
        if self._mcore_async_queue is not None:
            self._mcore_async_queue.maybe_finalize_async_calls(blocking, no_dist=not dist.is_initialized())

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def wait_async_saves(self) -> None:
        """Join every in-flight save on both async channels (thread-pool tail + mcore queue)."""
        # The mcore queue joins FIRST: its finalize stages the remote lease's completion
        # markers, which the base join's seal then uploads after every rank landed.
        self._maybe_finalize_mcore_async_saves(blocking=True)
        super().wait_async_saves()

    def _save_mcore_optimizer(
        self,
        checkpoint_dir: str,
        optimizer_config: 'MegatronOptimizerGroup',
        **kwargs,
    ):
        """Write the optimizer/scheduler/RNG state in mcore dist-ckpt format.

        With ``async_save=True`` the tensors are staged to host memory here and the shard writes
        move to an mcore async worker; the caller receives the AsyncRequest. Returns None on the
        synchronous path."""
        from megatron.core import dist_checkpointing
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.strategies.fully_parallel import FullyParallelSaveStrategyWrapper
        from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy

        iteration = optimizer_config.cur_step
        iter_dir = os.path.join(checkpoint_dir, f'iter_{iteration:07d}')
        os.makedirs(iter_dir, exist_ok=True)

        # The sharding type must match the data-parallel wrapper the strategy chose at wrap time
        # (Megatron-FSDP stores optimizer state as DTensors, plain DDP does not).
        sharded_sd_metadata = self.strategy.get_sharded_sd_metadata()

        no_save_rng = kwargs.pop('no_save_rng', False)
        rng_state = None if no_save_rng else self._get_rng_state()
        model = self.model

        is_lora = getattr(optimizer_config, 'adapter_name', _default_adapter_name) != _default_adapter_name
        state_dict = self._generate_state_dict(
            model=model,
            optimizer=optimizer_config.optimizer,
            opt_param_scheduler=optimizer_config.lr_scheduler,
            rng_state=rng_state,
            iteration=iteration,
            model_sd_kwargs={'metadata': sharded_sd_metadata},
            optim_sd_kwargs={'metadata': sharded_sd_metadata},
            trainable_only=is_lora,
        )

        # thread_count is read at save time, so setting it post-construction is safe;
        # non-torch_dist backends do not expose it and are skipped.
        thread_count = kwargs.pop('thread_count', 2)
        # Build TorchDistSaveShardedStrategy explicitly (mcore >= 0.19 defaults it internally):
        # the thread_count tweak and the wrapper below need a concrete instance.
        save_strategy = TorchDistSaveShardedStrategy(backend='torch_dist', version=1)
        if hasattr(save_strategy, 'thread_count'):
            save_strategy.thread_count = thread_count
        if mpu.get_data_parallel_world_size(with_context_parallel=True) > 1:
            save_strategy = FullyParallelSaveStrategyWrapper(
                save_strategy,
                mpu.get_data_parallel_group(with_context_parallel=True),
            )

        # Async staging is only sound under an initialized process group (the metadata finalize
        # holds a barrier); a single-process run has no skew to hide anyway.
        async_save = kwargs.pop('async_save', False) and dist.is_initialized()
        save_parameters = inspect.signature(dist_checkpointing.save).parameters
        save_options = {}
        if 'async_strategy' in save_parameters:
            # Avoid the optional nvidia-resiliency-ext queue on newer MCore.
            save_options['async_strategy'] = 'mcore'
        if 'content_metadata' in save_parameters:
            save_options['content_metadata'] = sharded_sd_metadata
        async_request = dist_checkpointing.save(
            state_dict,
            iter_dir,
            save_strategy,
            async_sharded_save=async_save,
            validate_access_integrity=True,
            **save_options,
        )
        if async_request is not None:
            # The strategy already staged the tensors to host memory; the queue's worker performs
            # the shard writes and the metadata finalize once every rank landed.
            return async_request

        if dist.is_initialized():
            dist.barrier()

        # Write tracker file (rank 0 only).
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            tracker_path = os.path.join(
                checkpoint_dir,
                'latest_checkpointed_iteration.txt',
            )
            with open(tracker_path, 'w') as f:
                f.write(str(iteration))

        logger.info(f'Saved mcore optimizer state at iteration {iteration} '
                    f'to {checkpoint_dir}')

    def _load_mcore_optimizer(
        self,
        checkpoint_dir: str,
        adapter_name: str = '',
        **kwargs,
    ):
        from megatron.core import dist_checkpointing
        from megatron.core import parallel_state as mpu
        from megatron.core import tensor_parallel
        from megatron.core.dist_checkpointing.serialization import get_default_load_sharded_strategy
        from megatron.core.dist_checkpointing.strategies.fully_parallel import FullyParallelLoadStrategyWrapper

        no_load_optim = kwargs.pop('no_load_optim', False)
        no_load_rng = kwargs.pop('no_load_rng', False)
        data_parallel_random_init = kwargs.pop('data_parallel_random_init', False)

        optimizer_config = self.optimizer_group.get(adapter_name or self._get_default_group(), )

        # Read iteration from tracker file.
        tracker_path = os.path.join(
            checkpoint_dir,
            'latest_checkpointed_iteration.txt',
        )
        iteration = self._read_iteration(tracker_path)
        if iteration == 0:
            # A resume that cannot find the optimizer state must not report success with the state unrestored.
            raise FileNotFoundError(f'No Megatron checkpoint to resume in {checkpoint_dir}: '
                                    'latest_checkpointed_iteration.txt is missing or empty.')

        iter_dir = os.path.join(checkpoint_dir, f'iter_{iteration:07d}')

        # Load common (non-sharded) state to inspect content metadata.
        common_state = dist_checkpointing.load_common_state_dict(iter_dir)
        sharded_sd_metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=common_state, )

        # Build optimizer / scheduler references for the sharded state dict.
        optimizer = optimizer_config.optimizer if not no_load_optim else None
        opt_param_scheduler = (optimizer_config.lr_scheduler if not no_load_optim else None)
        rng_state = self._get_rng_state() if not no_load_rng else None

        optim_sd_kwargs = dict(metadata=sharded_sd_metadata, is_loading=True)
        model_sd_kwargs = dict(metadata=sharded_sd_metadata)

        is_lora = adapter_name != _default_adapter_name
        sharded_state_dict = self._generate_state_dict(
            model=self.model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            rng_state=rng_state,
            iteration=iteration,
            model_sd_kwargs=model_sd_kwargs,
            optim_sd_kwargs=optim_sd_kwargs,
            trainable_only=is_lora,
        )

        # Load using fully-parallel strategy for speed.
        load_strategy = get_default_load_sharded_strategy(iter_dir)
        if mpu.get_data_parallel_world_size(with_context_parallel=True) > 1:
            load_strategy = FullyParallelLoadStrategyWrapper(
                load_strategy,
                mpu.get_data_parallel_group(with_context_parallel=True),
            )
        state_dict = dist_checkpointing.load(
            sharded_state_dict,
            iter_dir,
            load_strategy,
        )

        # Restore model weights.
        if len(self.model) == 1:
            self.model[0].load_state_dict(state_dict['model'], strict=False)
        else:
            for i, m in enumerate(self.model):
                key = f'model{i}'
                if key in state_dict:
                    m.load_state_dict(state_dict[key], strict=False)
        self._reload_offloaded_ple_tables()

        # Restore optimizer + LR scheduler.
        if not no_load_optim and optimizer is not None and 'optimizer' in state_dict:
            with torch.no_grad():
                optimizer.load_state_dict(state_dict['optimizer'])
            if (opt_param_scheduler is not None and 'opt_param_scheduler' in state_dict):
                from twinkle.module.scheduler import restore_opt_param_scheduler
                restore_opt_param_scheduler(opt_param_scheduler, state_dict['opt_param_scheduler'])

        if not no_load_rng and 'rng_state' in state_dict:
            rng = state_dict['rng_state']
            if isinstance(rng, (list, tuple)):
                rng_index = mpu.get_data_parallel_rank() if data_parallel_random_init else 0
                if rng_index >= len(rng):
                    raise ValueError(
                        f'Checkpoint contains {len(rng)} RNG states, but data-parallel rank {rng_index} was requested.')
                rng = rng[rng_index]
            random.setstate(rng['random_rng_state'])
            np.random.set_state(rng['np_rng_state'])
            torch.set_rng_state(rng['torch_rng_state'])
            # Backend-agnostic restore: tolerates ckpt produced on different backend
            # (returns None) and avoids hard-coded torch.cuda which crashes on NPU.
            Platform.set_device_rng_state(rng.get('cuda_rng_state'))
            tensor_parallel.get_cuda_rng_tracker().set_states(rng['rng_tracker_states'], )

        # Restore iteration counter.
        if optimizer_config is not None and 'iteration' in state_dict:
            optimizer_config.cur_step = state_dict['iteration']

        if dist.is_initialized():
            dist.barrier()

        logger.info(f'Resumed from mcore checkpoint at iteration {iteration} '
                    f'from {checkpoint_dir}')

    def _reload_offloaded_ple_tables(self) -> None:
        """Repopulate the CPU-offloaded PLE n-gram host tables after a distcp load.

        With ``NGRAM_EMBEDDING_CPU_OFFLOAD=1`` the tables are unregistered host tensors, so a Megatron
        checkpoint never carries them; they come from the HF model directory instead.
        """
        load_tables = getattr(self.strategy.bridge, 'load_offloaded_ple_tables', None)
        if load_tables is not None:
            load_tables(self.model, self._model_path)

    @staticmethod
    def _read_iteration(tracker_path: str) -> int:
        # All ranks must enter the all_reduce together; a missing tracker is treated as 0 and the
        # MAX reduction recovers the canonical iteration from any rank that read the file.
        iteration = 0
        if os.path.exists(tracker_path):
            with open(tracker_path) as f:
                iteration = int(f.read().strip())
        if torch.distributed.is_initialized():
            # Use Platform.get_local_device() to stay backend-agnostic
            # (CUDA / NPU / MPS); 'cuda' would crash on NPU.
            iters_dev = torch.tensor([iteration], dtype=torch.long, device=Platform.get_local_device())
            torch.distributed.all_reduce(iters_dev, op=torch.distributed.ReduceOp.MAX)
            iteration = int(iters_dev[0].item())
        return iteration

    def _merge_lora_adapters(self, adapter_name: str = 'default'):
        """Merge LoRA adapters into base model weights."""
        from mcore_bridge import LoraParallelLinear
        with torch.no_grad():
            for model in self.strategy.unwrap_model(self.model):
                for module in model.modules():
                    # LoraLayer (not just lora.Linear) so HF-side vit/aligner adapters of any
                    # layer type are merged into the exported checkpoint too.
                    if isinstance(module, (LoraParallelLinear, LoraLayer)):
                        module.merge(adapter_names=[adapter_name])

    def _unmerge_lora_adapters(self):
        """Unmerge LoRA adapters to restore training state."""
        from mcore_bridge import LoraParallelLinear
        with torch.no_grad():
            for model in self.strategy.unwrap_model(self.model):
                for module in model.modules():
                    if isinstance(module, (LoraParallelLinear, LoraLayer)):
                        module.unmerge()

    def _export_hf_config(self):
        """A copy of ``hf_config`` finalized for HF export: sync the MTP layer count from the
        mcore model config, and drop a stale ``quantization_config`` (exported safetensors are
        plain bf16/fp16 weights). The live ``self.hf_config`` stays untouched for training."""
        from copy import deepcopy
        hf_config = deepcopy(self.hf_config)
        mtp_num_layers = getattr(self.strategy.config, 'mtp_num_layers', None)
        if mtp_num_layers:
            text_config = hf_config.get_text_config()
            for key in ('num_nextn_predict_layers', 'mtp_num_hidden_layers'):
                if hasattr(text_config, key):
                    setattr(text_config, key, mtp_num_layers)
                    break
            else:
                text_config.num_nextn_predict_layers = mtp_num_layers
        if getattr(hf_config, 'quantization_config', None) is not None:
            try:
                delattr(hf_config, 'quantization_config')
            except AttributeError:
                hf_config.quantization_config = None
        return hf_config

    def _save_hf_format(self,
                        output_dir: str,
                        adapter_name: str,
                        lease: WriteLease,
                        lora_converter=None,
                        max_shard_size: str = '5GB',
                        head_adapter_keys=None,
                        head_module_names=()):
        """Save in HuggingFace format using bridge adapter.

        For distributed training:
        - All PP ranks participate in export (each has different layers)
        - Only global rank 0 actually writes shared config files
        - Uses barrier for synchronization

        For LoRA training:
        - Saves in PEFT format (adapter_model.safetensors + adapter_config.json)
        """
        # Check if this is LoRA training
        is_peft_format = (adapter_name != _default_adapter_name)
        is_global_zero = (not dist.is_initialized()) or dist.get_rank() == 0

        if is_global_zero:
            os.makedirs(output_dir, exist_ok=True)

        # Synchronize before saving
        if dist.is_initialized():
            dist.barrier()

        # Get the model (unwrap if DDP wrapped)
        model = self.strategy.unwrap_model(self.model)
        save_weights = self.strategy.bridge.save_weights
        save_kwargs = {
            'peft_format': is_peft_format,
            'adapter_name': adapter_name,
            'converter': lora_converter,
            'max_shard_size': max_shard_size,
        }
        # Newer mcore-bridge releases can preserve source-checkpoint tensors for modules Megatron
        # does not materialize; adapter checkpoints contain deltas only and ignore the flag.
        try:
            supports_missing_weights = 'save_missing_weights' in inspect.signature(save_weights).parameters
        except (TypeError, ValueError):
            supports_missing_weights = False
        if supports_missing_weights:
            save_kwargs['save_missing_weights'] = True
        saved_keys = save_weights(model, output_dir, **save_kwargs)

        # The attached head lives on the last PP stage while the adapter writer is global rank 0:
        # gather every rank's head keys (empty off the head stage) so rank 0 can unify them into
        # adapter_model.safetensors as modules_to_save keys -- the same on-disk form a native-head
        # adapter stores (base.py split_head_adapter_key is the load-side inverse).
        if is_peft_format:
            local = (head_adapter_keys or {}, list(head_module_names or ()))
            if dist.is_initialized():
                gathered = [None] * dist.get_world_size()
                dist.all_gather_object(gathered, local)
            else:
                gathered = [local]
            head_adapter_keys, head_module_names = {}, []
            for keys, names in gathered:
                head_adapter_keys.update(keys)
                for name in names:
                    if name not in head_module_names:
                        head_module_names.append(name)

        def _write_configs() -> None:
            self._export_hf_config().save_pretrained(output_dir)
            # Inference engines take their default sampling knobs from generation_config.json, which
            # save_pretrained writes only when the config carries one: backfill the source model's file.
            generation_config = os.path.join(output_dir, 'generation_config.json')
            source = os.path.join(self._model_path, 'generation_config.json')
            if not os.path.exists(generation_config) and os.path.isfile(source):
                shutil.copy(source, generation_config)
            # Only write adapter_config for a real PEFT adapter: merge_lora saves merged weights with
            # adapter_name='' while still PeftModel-wrapped; peft_config[''] would raise KeyError.
            if is_peft_format and isinstance(model[0], PeftModel):
                # The bridge owns the adapter's key format, so it reports the mount scope; an older
                # bridge that reports none falls back to the caller's requested targets below.
                mount_scope = getattr(self.strategy.bridge, 'peft_mount_scope', None)
                config = self._adapter_config_for_save(model[0].peft_config[adapter_name],
                                                       mount_scope(saved_keys) if mount_scope else None)
                if head_adapter_keys:
                    from safetensors.torch import load_file, save_file

                    config = with_head_modules_to_save(config, head_module_names)
                    adapter_path = os.path.join(output_dir, 'adapter_model.safetensors')
                    state = load_file(adapter_path)
                    overlap = set(state) & set(head_adapter_keys)
                    if overlap:
                        raise ValueError(f'head keys {sorted(overlap)} already written by the bridge; the attached '
                                         'head and a native modules_to_save head cannot both ride one adapter.')
                    state.update({k: v.contiguous() for k, v in head_adapter_keys.items()})
                    save_file(state, adapter_path)
                config.save_pretrained(output_dir)

        # Rank 0 alone writes the configs (avoid concurrent writers); its failure goes to the lease's seal,
        # which raises it on every rank.
        if is_global_zero:
            lease.run(_write_configs)

    @staticmethod
    def _adapter_config_for_save(config: PeftConfig, mount_scope=None) -> PeftConfig:
        """The adapter config a checkpoint records, carrying the LoRA scope its reload can act on.

        The config in use holds this host's expansion of the caller's target spec (per chunk, with
        backend-specific module names), which means nothing where the adapter is reloaded. The bridge
        owns the exported key format and reports ``mount_scope`` (target_modules / target_parameters),
        so the config names exactly what the file holds and PEFT injects nothing the file does not
        carry -- a keyword such as ``all-linear`` would also wrap the layers that were not trained.
        Without a scope (a bridge that reports none, a Megatron-format checkpoint) the caller's
        request, kept on the config as ``_requested_target_modules``, is recorded instead; an adapter
        added from a directory carries none and keeps the widest keyword.
        """
        from dataclasses import replace

        changes = {}
        if mount_scope and (mount_scope['target_modules'] or mount_scope['target_parameters']):
            changes['target_modules'] = mount_scope['target_modules']
            if mount_scope['target_parameters']:
                if 'target_parameters' not in config.__dataclass_fields__:
                    raise ValueError('This adapter adapts the stacked experts of a layer, which the installed peft '
                                     'loads through LoraConfig.target_parameters; upgrade peft to load or merge '
                                     'it.')
                changes['target_parameters'] = mount_scope['target_parameters']
        if 'target_modules' not in changes:
            changes['target_modules'] = getattr(config, '_requested_target_modules', None) or 'all-linear'
        from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES
        requested = getattr(config, '_requested_modules_to_save', None) or []
        hf_head = next((n for n in requested if n in NATIVE_HEAD_MODULE_NAMES and n != 'output_layer'), None)
        mts = list(config.modules_to_save or [])
        if hf_head and 'output_layer' in mts:
            # Reload (peft on the HF model, vLLM's whitelist) knows the HF name, not mcore's.
            changes['modules_to_save'] = [hf_head if n == 'output_layer' else n for n in mts]
        return replace(config, **changes)

    def _save_megatron_format(self, output_dir: str, adapter_name: str, lora_converter=None):
        """Save in Megatron checkpoint format."""
        is_global_zero = (not dist.is_initialized()) or dist.get_rank() == 0
        os.makedirs(output_dir, exist_ok=True)
        state_dict = self._get_trainable_parameters(adapter_name)
        cpu_state_dict = {}
        for k, v in state_dict.items():
            if lora_converter is not None:
                kv = lora_converter(k, v)
                if kv is None:
                    continue
                k, v = kv
            if k is not None and v is not None:
                cpu_state_dict[k] = v.cpu()

        # Save with rank info for distributed checkpointing
        rank = dist.get_rank() if dist.is_initialized() else 0
        checkpoint_path = os.path.join(output_dir, f'model_rank{rank}.pt')
        torch.save(cpu_state_dict, checkpoint_path)
        # Save shared config on global rank 0 only (avoid concurrent writers).
        model = self.strategy.unwrap_model(self.model)
        if is_global_zero:
            self.hf_config.save_pretrained(output_dir)
            if isinstance(model[0], PeftModel):
                self._adapter_config_for_save(model[0].peft_config[adapter_name]).save_pretrained(output_dir)

        # Finalize barrier: ensure all ranks finish writing model_rank*.pt
        # before the caller proceeds (e.g. uploading / loading the ckpt).
        if dist.is_initialized():
            dist.barrier()

    def _save_tokenizer(self, output_dir: str, **kwargs):
        from twinkle.utils import is_last_rank
        if not is_last_rank():
            return

        adapter_name = kwargs.pop('adapter_name', _default_adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        template_ins = optimizer_config.template
        if template_ins is not None:
            template_ins.processor.save_pretrained(output_dir)
        else:
            self._default_tokenizer.save_pretrained(output_dir)

    @remote_function(execute='first')
    def get_state_dict(self, **kwargs):
        """Get trainable state dict.

        Args:
            **kwargs: Additional arguments.

        Returns:
            State dict of trainable parameters.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        return self._get_trainable_parameters(adapter_name)

    def get_hf_state_dict(self,
                          adapter_name: str = '',
                          only_adapted_modules: bool = False) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Yield model weights in HuggingFace format, one by one (generator to avoid OOM).

        Preferred for weight synchronization to vLLM: converts Megatron->HF on the fly, avoids
        loading all weights into memory, and works with IPCWeightLoader's bucket transfer.
        """
        model = self.strategy.unwrap_model(self.model)
        bridge_export = self.strategy.bridge.export_weights
        is_peft = any(isinstance(item, PeftModel) for item in model)
        export_kwargs = hf_export_kwargs(
            bridge_export,
            self.optimizer_group,
            self._get_default_group(),
            only_adapted_modules,
            model=model,
            allow_skip_unsupported=only_adapted_modules or is_peft)
        yield from bridge_export(
            model,
            target_device=None,  # Keep on current device for IPC transfer
            only_master_rank=False,  # All ranks participate in weight sync
            peft_format=bool(adapter_name),
            adapter_name=adapter_name if adapter_name else None,
            tqdm_desc='Weight sync: ',
            **export_kwargs,
        )

    def _patch_adapter(self, adapter_name: str, config_or_dir: Union[PeftConfig, str, Dict[str, Any]], **kwargs):
        assert adapter_name, 'Use a non-empty adapter_name'
        # freeze_* drive the multimodal 'all-linear' target expansion in get_target_modules; popped so they
        # do not leak into get_peft_model. Defaults match dev's TunerConfig defaults.
        freeze_llm = kwargs.pop('freeze_llm', False)
        freeze_vit = kwargs.pop('freeze_vit', True)
        freeze_aligner = kwargs.pop('freeze_aligner', True)
        model = self.strategy.unwrap_model(self.model)
        original_target_modules: Union[str, List[str]] = []
        original_modules_to_save: List[str] = []
        if isinstance(config_or_dir, str):
            config_or_dir = HubOperation.download_model(config_or_dir)
        else:
            if isinstance(config_or_dir, dict):
                config_or_dir = LoraConfig(**config_or_dir)
            # Capture the caller's target spec BEFORE the per-chunk expansion loop (each chunk has its
            # own names); a str stays a str so a regex reaches PEFT as re.fullmatch, not suffix matching.
            original_target_modules = config_or_dir.target_modules or []
            original_modules_to_save = list(config_or_dir.modules_to_save or [])
            # The loop overwrites target_modules on this very object with each chunk's expansion. The
            # request stays reachable beside it: it is what a saved adapter_config has to record.
            config_or_dir._requested_target_modules = original_target_modules
            config_or_dir._requested_modules_to_save = original_modules_to_save

        _models = []
        for _model in model:
            if isinstance(config_or_dir, str):
                _model = PeftModel.from_pretrained(
                    _model, config_or_dir, adapter_name=adapter_name, is_trainable=kwargs.get('is_trainable', True))
                config = _model.peft_config
            else:
                config = config_or_dir

                # Expand target_modules (e.g., 'all-linear' -> this chunk's actual module names) per chunk.
                if original_target_modules:
                    config.target_modules = self.get_target_modules(
                        _model,
                        original_target_modules,
                        freeze_llm=freeze_llm,
                        freeze_vit=freeze_vit,
                        freeze_aligner=freeze_aligner)
                # Expand the modules_to_save shorthands per chunk too ('all-embedding'; 'all-norm' is
                # rejected inside get_modules_to_save -- mcore fuses norm into its linear layers).
                if original_modules_to_save:
                    config.modules_to_save = self.get_modules_to_save(_model, original_modules_to_save)

                # peft's config snapshot reads per-layer attributes globally; weights are per-layer
                # correct, so the read is scoped to the get_peft_model call.
                with peft_config_snapshot(getattr(_model, 'config', None)):
                    _model = get_peft_model(_model, config, adapter_name=adapter_name)  # noqa
            _models.append(_model)
        self.model = _models

        # Audit LoRA mounts so a MoE all-linear adapter cannot silently drop its experts: count the
        # expert LoraParallelLinear wrappers and fail loudly if all-linear was requested on a model
        # with fused experts (TEGroupedLinear) yet none were mounted (the attention-only silent miss).
        from mcore_bridge.tuners.lora import LoraParallelLinear
        from megatron.core.extensions.transformer_engine import TEGroupedLinear
        total_lora = expert_mounts = 0
        grouped_present = False
        for chunk in self.model:
            # named_modules visits a wrapper's base_layer too, so one pass sees both the mounts and
            # the grouped experts left unmounted.
            for module in chunk.modules():
                if isinstance(module, LoraParallelLinear):
                    total_lora += 1
                    expert_mounts += int(module.is_expert)
                elif isinstance(module, TEGroupedLinear):
                    grouped_present = True
        logger.info(f'LoRA mount audit adapter={adapter_name}: total={total_lora} expert={expert_mounts} '
                    f'fused_moe_present={grouped_present}')
        requested_all_linear = (
            original_target_modules == 'all-linear'
            or (isinstance(original_target_modules, (list, tuple)) and 'all-linear' in original_target_modules))
        if requested_all_linear and grouped_present and expert_mounts == 0:
            raise ValueError(f'all-linear LoRA requested on a fused-MoE model but no expert LoRA mounted '
                             f'(total={total_lora}, expert=0). The expert target expansion silently missed; '
                             'refusing to train an attention-only adapter.')

        # peft's mark-only-adapters-as-trainable sweep froze the attached task readout head;
        # re-activation rules live on the task's spec (no-op without that task's component).
        decision_spec = get_task_spec_obj('decision')
        for chunk in self.model:
            decision_spec.reactivate(chunk)
        from mcore_bridge.utils import clear_frozen_quant_init_stash  # lazy: MindSpeed patch ordering
        clear_frozen_quant_init_stash(self.model, logger=logger)

        # Create optimizer group for adapter
        self.optimizer_group[adapter_name] = self._construct_default_optimizer_group()
        self.optimizer_group[adapter_name].adapter_name = adapter_name
        self.optimizer_group[adapter_name].adapter_config = config  # noqa
        self.optimizer_group[adapter_name].gradient_accumulation_steps = kwargs.get('gradient_accumulation_steps', 1)
        # Template class uses self.processor, not .tokenizer.
        self._default_tokenizer = self.optimizer_group[adapter_name].template.processor
        self.active_group = adapter_name

    @remote_function(dispatch='all', sync=True, timeout=3600)
    def add_adapter_to_model(
        self,
        adapter_name: str,
        config_or_dir: Union[Dict[str, Any], LoraConfig, str],
        **kwargs,
    ):
        """Add LoRA adapter to model.

        Args:
            adapter_name: Name of the adapter.
            config_or_dir: LoRA config or path to saved adapter.
            **kwargs: Additional arguments.
        """
        self._patch_adapter(adapter_name, config_or_dir, **kwargs)
        # New adapter modules may be created in training mode; invalidate the frozen-actor shortcut.
        self._eval_mode = False

    @remote_function(dispatch='all')
    def set_template(self, template_cls: Union[Template, Type[Template], str], **kwargs):
        """Set template for input encoding.

        Args:
            template_cls: Template class or string name.
            **kwargs: Additional arguments.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        optimizer_config.template = construct_template(template_cls, _default_model_id=self.tokenizer_id, **kwargs)

    @remote_function(dispatch='all')
    def set_processor(self, processor_cls: Union[InputProcessor, Type[InputProcessor], str, Callable], **kwargs):
        """Set input processor.

        Args:
            processor_cls: Processor class or string name.
            **kwargs: Additional arguments.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        kwargs['framework'] = 'megatron'
        # processor/base.py: self.device_mesh.cp_world_size
        kwargs['device_mesh'] = kwargs.get('device_mesh', self.device_mesh)
        kwargs = {**self._processor_kwargs(), **kwargs}
        processor = construct_class(processor_cls, InputProcessor, twinkle.processor, **kwargs)
        if processor.padding_free and not self.variable_seq_lengths:
            raise ValueError('padding_free=True requires variable_seq_lengths=True in MegatronModel. '
                             'Padding-free packing merges sequences into batch=1, making fixed-length '
                             'microbatch slicing impossible.')
        optimizer_config.processor = processor

    @remote_function(execute='first', lazy_collect=False)
    def get_train_configs(self, **kwargs):
        """Get training configuration summary.

        Args:
            **kwargs: Additional arguments.

        Returns:
            Configuration summary string.
        """
        adapter_name = kwargs.pop('adapter_name', self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]

        expr = 'Backend: Megatron-Core\n'
        expr += f'DP size: {self.device_mesh.dp_world_size}\n'
        expr += f'TP size: {self.device_mesh.tp_world_size}\n'
        expr += f'  - VPP size: {self.device_mesh.vpp_size}\n'
        expr += f'PP size: {self.device_mesh.pp_world_size}\n'
        expr += f'CP size: {self.device_mesh.cp_world_size}\n'
        expr += f'EP size: {self.device_mesh.ep_size}\n'
        expr += f'Sequence Parallel: {self.strategy.sequence_parallel}\n'

        if optimizer_config.adapter_config is not None:
            config = optimizer_config.adapter_config.__dict__
            config = {key: str(value) for key, value in config.items() if value is not None}
            expr += f'Adapter config:\n{json.dumps(config, indent=2, ensure_ascii=False)}\n'

        if optimizer_config.optimizer:
            expr += f'Optimizer: {optimizer_config.optimizer.__class__.__name__}\n'
            expr += f'Learning rate: {_first_optimizer_lr(optimizer_config.optimizer)}\n'
        if optimizer_config.lr_scheduler:
            expr += f'LR scheduler: {optimizer_config.lr_scheduler.__class__.__name__}\n'
        expr += f'Gradient accumulation steps: {optimizer_config.gradient_accumulation_steps}\n'

        return expr

    # ── Checkpoint Engine (from CheckpointEngineMixin) ──────────────────
    # get_hf_state_dict() does TP allgather / PP distribution: all model ranks MUST run it concurrently.

    def _get_weight_generator(
        self,
        adapter_name: str = None,
        base_sync_done: bool = False,
        merge_and_sync: bool = False,
        model_keys: List[str] = None,
        **kwargs,
    ):
        if adapter_name is None:
            adapter_name = self._get_default_group()

        @contextmanager
        def merge_lora():
            with merged_lora_adapters(self.strategy.unwrap_model(self.model)):
                yield

        # A merged publication carries the policy and must fold the adapter in on EVERY call;
        # base_sync_done only separates base from adapter in the LoRA-only protocol.
        merged_peft = merge_and_sync and any(
            isinstance(_model, PeftModel) for _model in self.strategy.unwrap_model(self.model))
        if adapter_name and (base_sync_done or merged_peft):
            # The first base model synchronization finished, and is lora training
            if merge_and_sync:

                def weight_generator():
                    with merge_lora():
                        names = []
                        for name, tensor in self.get_hf_state_dict(adapter_name='', only_adapted_modules=True):
                            if name is None or tensor is None:
                                continue
                            # Skip LoRA-specific weights for base model sync
                            if is_lora_key(name):
                                continue
                            name = normalize_param_name(name, keep_base_layer=False)
                            names.append(name)
                            yield name, tensor
                        print_weight_example(names)
                        logger.info('Merged LoRA sync exported %d tensors.', len(names))

            else:

                def weight_generator():
                    names = []
                    for name, tensor in self.get_hf_state_dict(adapter_name=adapter_name):
                        if name is None or tensor is None:
                            continue
                        if 'lora' not in name:
                            continue
                        name = normalize_param_name(name, keep_base_layer=True)
                        names.append(name)
                        yield name, tensor
                    print_weight_example(names)
        else:
            # Need to synchronize the base model
            # First full base-model sync.
            def _raw_weights(with_base_layer=False):
                names = []
                for name, tensor in self.get_hf_state_dict(adapter_name=''):
                    if name is None or tensor is None:
                        continue
                    # Skip LoRA-specific weights for base model sync
                    if is_lora_key(name):
                        continue
                    name = normalize_param_name(name, keep_base_layer=False)
                    if with_base_layer:
                        name = add_base_layer_suffix(name, model_keys)
                    names.append(name)
                    yield name, tensor
                print_weight_example(names)

            def weight_generator():
                # Add the ``.base_layer.`` suffix when the sampler runs with enable_lora; the rename
                # self-guards via model_keys, so it is a no-op for full-param.
                if not merge_and_sync:
                    yield from _raw_weights(True)
                else:
                    yield from _raw_weights(False)

        return weight_generator()

    # ── Paired EMA support (policy→reference via checkpoint-engine) ─────────
    # Transport is inherited from CheckpointEngineMixin; the weight-source hooks below feed it.

    @contextmanager
    def _adapters_merged_in_place(self):
        """Fold every chunk's LoRA into its base weights for the duration of the block, then undo it.

        The merged base parameter is what a bare reference holds, so a PEFT policy's stream skips the
        adapter tensors and spells the base weights the bare way (same rule as the transformers
        backend's paired EMA).
        """
        models = self.strategy.unwrap_model(self.model)
        with merged_lora_adapters(models):
            yield models

    def _get_local_weight_generator(self):
        """Yield (name, local_param_data) for this rank's Megatron shard.

        Iterates each model chunk's named_parameters directly — no HF conversion,
        no TP allgather.  Names are prefixed with ``chunk{i}.`` to disambiguate VPP
        chunks.  The paired reference (same parallel_spec) uses identical naming. A PEFT chunk is
        read with its adapter merged and spelled like the bare reference.
        """
        with self._adapters_merged_in_place() as models:
            for chunk_idx, chunk in enumerate(models):
                merged = isinstance(chunk, PeftModel)
                for name, param in chunk.named_parameters():
                    if merged:
                        if is_lora_key(name):
                            continue
                        name = normalize_param_name(name, keep_base_layer=False)
                    yield f'chunk{chunk_idx}.{name}', param.data

    def _get_local_ema_source_state(self):
        """The in-process EMA source: the merged, bare-spelled local shards (see the generator above)."""
        return dict(self._get_local_weight_generator())

    def _get_local_state_dict(self):
        """Return {name: param_data} for this rank's local Megatron shard."""
        models = self.strategy.unwrap_model(self.model)
        state = {}
        for chunk_idx, chunk in enumerate(models):
            for name, param in chunk.named_parameters():
                state[f'chunk{chunk_idx}.{name}'] = param.data
        return state

    @remote_function(collect='first', lazy_collect=False)
    def get_peft_config_dict(self, adapter_name: str = None) -> Optional[Dict[str, Any]]:
        """Return the PEFT config as a dict for vLLM's PEFTHelper.

        Used by CheckpointEngineManager for LoRA-only weight sync.

        Returns:
            PEFT config dict, or None if no LoRA adapter is present.
        """
        if adapter_name is None:
            adapter_name = self._get_default_group()
        optimizer_config = self.optimizer_group.get(adapter_name)
        if optimizer_config is None or optimizer_config.adapter_config is None:
            return None
        config = optimizer_config.adapter_config
        if isinstance(config, dict):
            config = config.get(adapter_name, next(iter(config.values())))
        target_modules = config.target_modules
        config.target_modules = 'all-linear'
        _peft_config = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
        config.target_modules = target_modules
        _peft_config['target_modules'] = target_modules
        # The bridge owns the exported expert layout; declare it so the sampler forwards the tensors
        # without inspecting them. vLLM's PEFTHelper drops unknown keys, so this ride-along is safe.
        hf_experts_fused = getattr(self.strategy.bridge, 'hf_experts_fused', None)
        _peft_config['moe_lora_fused'] = bool(hf_experts_fused()) if hf_experts_fused else False
        return _peft_config

    def _tower_prefixes(self):
        """Tower roles in mcore parameter-name space, resolved from the live model chunks.

        Consumed by ``TrainableModel.freeze_parameters(freeze_towers=...)`` so the full-parameter
        path honors freeze_llm / freeze_vit / freeze_aligner on the Megatron backend too. mcore names
        differ from HF names, so the transformers ``model_arch`` prefixes do not transfer; the
        partition comes from the multimodal chunk's ``visual_cls`` (the same source the per-tower LR
        grouping reads). A plain GPTModel resolves to empty roles, leaving the knobs inert.
        """
        from twinkle.module.optimizer import resolve_megatron_tower_prefixes

        return resolve_megatron_tower_prefixes(self.model)

    @staticmethod
    def get_target_modules(model: 'torch.nn.Module',
                           target_modules: Union[str, List[str]],
                           *,
                           freeze_llm: bool = False,
                           freeze_vit: bool = True,
                           freeze_aligner: bool = True) -> Union[str, List[str]]:
        """Expand the ``all-*`` keywords into concrete module names, honouring the freeze_* partition.

        On a multimodal model an ``all-*`` keyword must respect freeze_llm / freeze_vit /
        freeze_aligner (by default only the language model is adapted). The tower partition is
        read from the live model, never hardcoded; explicit names are kept verbatim.
        """
        import torch

        # A regex (str) is returned as is: PEFT applies re.fullmatch to a str and suffix matching to a
        # list; a keyword str ('all-linear') is wrapped here and takes the expansion below.
        keywords = ('all-linear', 'all-embedding', 'all-router')
        if isinstance(target_modules, str):
            if target_modules not in keywords:
                return target_modules
            target_modules = [target_modules]

        def find_all_linears(model: torch.nn.Module) -> List[str]:
            from megatron.core.extensions.transformer_engine import (TEGroupedLinear, TELayerNormColumnParallelLinear,
                                                                     TELinear)

            from twinkle.model.tasks import ALL_HEAD_MODULE_NAMES

            def _cond(name: str, module: torch.nn.Module) -> bool:
                # A readout head is trained in full through modules_to_save; LoRA-wrapping it leaves the
                # random base head unsaved. Exclude the whole head subtree, as the transformers path does.
                if any(seg in ALL_HEAD_MODULE_NAMES for seg in name.split('.')) or 'lora' in name:
                    return False
                if isinstance(module, (TELinear, TELayerNormColumnParallelLinear, TEGroupedLinear, torch.nn.Linear)):
                    return True
                return False

            return _find_layers(model, _cond)

        def find_router(model: torch.nn.Module) -> List[str]:
            from megatron.core.transformer.moe.router import TopKRouter
            return _find_layers(model, lambda name, module: isinstance(module, TopKRouter) and 'lora' not in name)

        # Explicit names are kept verbatim; only the all-* keywords are expanded (and, on a
        # multimodal model, filtered by tower).
        explicit = [t for t in target_modules if t not in keywords]
        expanded: List[str] = []
        if 'all-linear' in target_modules:
            expanded += find_all_linears(model)
        if 'all-embedding' in target_modules:
            expanded += _find_embedding(model)
        if 'all-router' in target_modules:
            expanded += find_router(model)

        from twinkle.module.optimizer import resolve_megatron_tower_prefixes
        tower_prefixes = resolve_megatron_tower_prefixes([model])
        is_multimodal = bool(tower_prefixes['vision_tower'] or tower_prefixes['aligner'])
        if is_multimodal and any(keyword in target_modules for keyword in keywords):
            if freeze_llm and freeze_vit and freeze_aligner:
                raise ValueError('freeze_llm / freeze_vit / freeze_aligner are all True, so a multimodal '
                                 'LoRA has no tower left to adapt. Unfreeze at least one of them.')
            frozen = {'language_model': freeze_llm, 'vision_tower': freeze_vit, 'aligner': freeze_aligner}
            # Longest prefix first, so the aligner (nested under the vision tower) is classified
            # as the aligner rather than the tower; a module in no declared tower is dropped.
            ranked = sorted(((prefix, role) for role, prefixes in tower_prefixes.items() for prefix in prefixes),
                            key=lambda item: -len(item[0]))
            kept = []
            for name in expanded:
                role = next((r for prefix, r in ranked if name.startswith(prefix)), None)
                if role is not None and not frozen[role]:
                    kept.append(name)
            expanded = kept
        return list(set(explicit + expanded))

    @staticmethod
    def get_modules_to_save(model: 'torch.nn.Module', modules_to_save: List[str]) -> List[str]:
        """Expand the ``modules_to_save`` shorthands into concrete mcore module names.

        Only ``'all-embedding'`` is expanded; ``'all-norm'`` is rejected (mcore fuses the
        normalization into its linear layers, so there is no standalone norm module).
        """
        if 'all-norm' in modules_to_save:
            raise ValueError("modules_to_save 'all-norm' is not supported on the megatron backend: mcore fuses the "
                             'normalization into its linear layers, so there is no standalone norm module to save. '
                             'List the concrete module names to save instead.')
        names = list(modules_to_save)
        if 'all-embedding' in names:
            names = [m for m in names if m != 'all-embedding']
            found = _find_embedding(model)
            if not found:
                logger.warning("modules_to_save 'all-embedding' matched no mcore embedding module; ignored.")
            names += found
        from twinkle.model.tasks import HEAD_MODULE_NAMES, NATIVE_HEAD_MODULE_NAMES
        if any(n in NATIVE_HEAD_MODULE_NAMES for n in names):
            # mcore calls the readout head 'output_layer'; the caller asks for the HF name, which
            # matches no module here and would leave the head frozen and absent from the adapter.
            leaves = {name.rsplit('.', 1)[-1] for name, _ in model.named_modules()}
            # An attached readout head rides its own save slot; translating would wrap the LM head.
            if 'output_layer' in leaves and not leaves & set(HEAD_MODULE_NAMES):
                names = ['output_layer' if n in NATIVE_HEAD_MODULE_NAMES and n not in leaves else n for n in names]
        return list(dict.fromkeys(names))

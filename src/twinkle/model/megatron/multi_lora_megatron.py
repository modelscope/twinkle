# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import os
import random
import re
import torch
import torch.distributed as dist
import torch.nn as nn
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from peft import LoraConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoConfig, PretrainedConfig
from typing import Any, Callable, Dict, List, Literal, Optional, Type, Union

from twinkle import DeviceMesh, Platform, remote_class, remote_function, requires, template, torch_util
from twinkle.data_format import InputFeature, Trajectory
from twinkle.hub import HubOperation
from twinkle.loss import Loss
from twinkle.metric import Metric
from twinkle.module.scheduler import restore_opt_param_scheduler
from twinkle.processor import InputProcessor
from twinkle.utils import get_logger, seed_from_env
from twinkle.utils.safetensors import load_state_dict, save_state_dict
from twinkle.utils.trainer_state import dump_trainer_state, load_trainer_state, resume_timeout_s
from ..base import ModelLoaderProtocol, accept_head_modules_to_save, split_head_adapter_key
from ..multi_lora import MultiLora, MultiLoraTaskHeadSlots
from ..tasks import ALL_HEAD_MODULE_NAMES, get_task_spec_obj
from .megatron import MegatronModel, MegatronOptimizerGroup
from .mtp.mtp import MtpTrainingState
from .strategy import MegatronStrategy
from .utils._mindspeed_runtime import ensure_mindspeed_adaptor_patched, finalize_megatron_npu_patches

logger = get_logger()


@contextmanager
def _seq_cls_head_lora_load_gate(bridge):
    """Let mcore-bridge restore a LoRA-only sequence classification head.

    mcore-bridge 1.6.4 checks for ``score.weight`` before entering its head loader,
    but a PEFT checkpoint contains only ``score.lora_A/B.weight``. Provide the key
    as a load-time gate; the LoRA branch never reads the corresponding base tensor.
    """
    required = ('_convert_post_process', '_peft_format', 'hf_score_key', 'config')
    if any(not hasattr(bridge, name) for name in required):
        raise RuntimeError('seq_cls head LoRA restore requires the mcore-bridge 1.6.4 loader API')
    original = bridge._convert_post_process

    def convert_post_process(mg_model, hf_state_dict, hf_prefix, to_mcore):
        if to_mcore and bridge._peft_format and bridge.config.task_type == 'seq_cls':
            head_key = bridge.hf_score_key
            module_key, _, param_key = head_key.rpartition('.')
            lora_key = f'{module_key}.lora_A.{param_key}'
            if head_key not in hf_state_dict and lora_key in hf_state_dict:
                hf_state_dict = dict(hf_state_dict)
                hf_state_dict[head_key] = hf_state_dict[lora_key]
        return original(mg_model, hf_state_dict, hf_prefix, to_mcore)

    bridge._convert_post_process = convert_post_process
    try:
        yield
    finally:
        bridge._convert_post_process = original


def _pin_dynamo_static_defaults():
    """Pin the multi-tenant static-specialization knobs as PROCESS-GLOBAL dynamo defaults.

    torch>=2.9 keeps config overrides in a per-context ContextVar that the Ray actor's compile-time
    recompile-limit check does not inherit, so set each entry's ``default`` (the shared fallback):
    static specialization (no automatic dynamic entry to shadow a static one) plus a large recompile
    cache then hold wherever the compile runs. torch < 2.9 uses plain module attributes, written
    directly. Only this multi-LoRA host calls it; a single-tenant MegatronModel keeps the defaults.
    """
    import torch._dynamo
    config = torch._dynamo.config
    if not hasattr(config, '_config'):
        config.automatic_dynamic_shapes = False
        config.cache_size_limit = max(config.cache_size_limit, 256)
        config.accumulated_cache_size_limit = max(config.accumulated_cache_size_limit, 1024)
        return
    entries = config._config
    rl = 'recompile_limit' if 'recompile_limit' in entries else 'cache_size_limit'
    arl = 'accumulated_recompile_limit' if 'recompile_limit' in entries else 'accumulated_cache_size_limit'
    entries['automatic_dynamic_shapes'].default = False
    entries[rl].default = max(entries[rl].default, 256)
    entries[arl].default = max(entries[arl].default, 1024)


@remote_class(execute='all')
class MultiLoraMegatronModel(MegatronModel):
    # Class-level defaults (_head_task / task_head_slots) are inherited from TrainableModel
    # -- see the attached-head lifecycle there; a slot-less host reads as None either way.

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
        max_loras: int = 5,
        max_r: int = 32,
        max_length: int = 8192,
        target_modules: Union[List[str], str] = 'all-linear',
        task: Optional[str] = None,
        task_head_loader: Optional[tuple] = None,
        num_labels: Optional[int] = None,
        max_num_labels: int = 100,
        **kwargs,
    ):
        # Set before importing the backend or creating a CUDA context.
        if MegatronStrategy.uses_fsdp(ddp_config):
            os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '32'
        else:
            os.environ.setdefault('CUDA_DEVICE_MAX_CONNECTIONS', '1')
        requires('megatron_core')
        new_special_tokens = kwargs.pop('new_special_tokens', None)
        if new_special_tokens:
            # Tenants share one frozen base tokenizer/embedding, so the vocab cannot be grown here;
            # pre-grow the tokenizer or use the single-tenant MegatronModel.
            raise ValueError('new_special_tokens is not supported on the multi-LoRA model.')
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
        self.use_distributed_optimizer = False
        kwargs.pop('use_distributed_optimizer', None)
        self.variable_seq_lengths = kwargs.get('variable_seq_lengths', True)
        # Mirrors MegatronModel.__init__: forward_backward reads _fused_log_probs to decide the fused
        # logp path; this parallel __init__ must initialise it too (popped so it never reaches strategy).
        self._fused_log_probs = bool(kwargs.pop('fused_log_probs', False))
        self.optimizer_group = {}
        # Popped here so neither key reaches MegatronStrategy / ModelConfig; mirrors the parent.
        self._router_replay_enabled = bool(kwargs.pop('enable_router_replay', False))
        self._router_replay_applied = False
        if self._router_replay_enabled:
            kwargs['moe_enable_routing_replay'] = True
        # Same twinkle-side MTP intent the parent reads: non-destructive (get, not pop) so mtp_freeze
        # forwards to the bridge ModelConfig, which freezes the heads at build time (single owner).
        self._mtp_freeze_intent = bool(kwargs.get('mtp_freeze', False))
        # Multi-tenant compile determinism: every shape gets its own STATIC specialization and a large
        # recompile cache, pinned as process-global dynamo defaults (see _pin_dynamo_static_defaults).
        _pin_dynamo_static_defaults()
        torch_util.set_device()
        # mcore requires an initialised process group even at world_size==1.
        self._try_init_process_group(force=True)
        ensure_mindspeed_adaptor_patched()
        requires('mcore_bridge')
        import mcore_bridge  # noqa: F401
        finalize_megatron_npu_patches()

        kwargs.update({
            'recompute_granularity': recompute_granularity,
            'recompute_modules': recompute_modules,
            'recompute_method': recompute_method,
            'recompute_num_layers': recompute_num_layers,
            'variable_seq_lengths': self.variable_seq_lengths,
        })
        seed = kwargs.pop('seed', None) or seed_from_env(42)
        model_loader: Optional[ModelLoaderProtocol] = kwargs.pop('model_loader', None)
        if config is not None:
            self.hf_config = config
        elif model_loader is not None:
            # Same caller-supplied builder contract as MegatronModel (see ModelLoaderProtocol): only the
            # config hooks apply on this backend -- mcore builds the module and the bridge loads weights.
            self.hf_config = model_loader.process_config(model_loader.build_config(self._model_path))
        else:
            self.hf_config = AutoConfig.from_pretrained(self._model_path, trust_remote_code=True)
        self.strategy = MegatronStrategy(
            self._model_path,
            self.device_mesh,
            mixed_precision=mixed_precision,
            config=self.hf_config,
            ddp_config=ddp_config or {},
            seed=seed,
            use_distributed_optimizer=self.use_distributed_optimizer,
            **kwargs)
        self.model: List[nn.Module] = self.strategy.create_megatron_model(load_weights)
        MegatronPeft().__call__()
        from twinkle.patch.megatron_clip_chunk import patch_megatron_clip_chunk

        patch_megatron_clip_chunk()
        self.multi_adapter = MultiLora(max_loras=max_loras, max_r=max_r, max_length=max_length)
        self.model = self.multi_adapter.patch(self.model, target_modules=target_modules)
        # Head slots: one slot module per LoRA slot on the last-PP chunk, built BEFORE the wrap so every
        # slot's parameters enter the DDP machinery; task/num_labels only DEFAULT a tenant that names none.
        self._default_head_task = task or ('decision' if task_head_loader is not None else None)
        self._default_num_labels = num_labels
        self.max_num_labels = max_num_labels
        self.task_head_slots = MultiLoraTaskHeadSlots(
            max_loras, max_num_labels=max_num_labels, decision_loader=task_head_loader)
        self._build_task_head_slots()
        # Head leaves must be trainable while mcore DDP wraps (the reducer discovers them once),
        # then freeze every unbound leaf -- the head-side twin of the LoRA slot mask.
        with self.task_head_slots.trainable_slots(self._task_head_host()):
            self.model = self.strategy.wrap_model(self.model)
            self.strategy.finish_param_config(self.model, None)
            self.multi_adapter.save_initial_weights()
            # The wrap broadcast the parameters across DP; a release must restore that basis.
            self.task_head_slots.refresh_initial_weights(self._task_head_host(), self.multi_adapter._read_param_tensor)
        self._model_wrapped = True
        self._finish_config = True
        # Active group for compatibility with single adapter
        self.active_group = None
        # Inherited forward_backward reads this before any tenant adapter is added.
        self._mtp = MtpTrainingState()
        # The bridge froze the heads at build time (config.mtp_freeze); twinkle only records the
        # intent for the LoRA warn/export paths (single freeze owner: the bridge).
        self._mtp.frozen = self._mtp_freeze_intent
        self.multi_adapter.reset_adapter_status()
        # Per-tenant gradients parked between requests; see ``_stashed_gradients``.
        self._tenant_grads: Dict[str, Dict[nn.Parameter, Optional[torch.Tensor]]] = {}

    def _check_adapter_valid(self, adapter_name: str):
        assert adapter_name and adapter_name in self.optimizer_group, (f'Use a valid adapter_name first, '
                                                                       f'current is: {adapter_name}')

    def _lazy_wrap_model(self):
        pass

    def _lazy_finish_param_config(self):
        pass

    def _build_task_head_slots(self) -> None:
        """Pre-allocate the head slots on the last-PP chunk (see ``MultiLoraTaskHeadSlots``).

        Building and its validation live on the shared TrainableModel lifecycle
        (``_build_task_head``); only the megatron placement (place onto the last-PP
        chunk) is backend-specific and stays here. Only the last pipeline stage
        builds -- the other stages carry no heads, so their bind/release calls keep
        the bookkeeping only and the optimizer-side filter matches nothing there."""
        from megatron.core import mpu
        if not mpu.is_pipeline_last_stage():
            return
        standard = get_task_spec_obj(MultiLoraTaskHeadSlots.STANDARD_HEAD)
        loader = self.task_head_slots.decision_loader

        def place(head):
            return standard.place_megatron_head(head, self.model[-1])

        builders = {
            MultiLoraTaskHeadSlots.STANDARD_HEAD:
            lambda: place(standard.build_head(self.hf_config, self.max_num_labels))
        }
        if loader is not None:
            builders[
                MultiLoraTaskHeadSlots.DECISION_HEAD] = lambda: place(self._build_task_head('decision', loader, None))
        self.task_head_slots.build(self._task_head_host(), builders)

    def _bind_task_head_slot(self, adapter_name: str, task: str, num_labels: Optional[int],
                             task_head_loader: Optional[tuple]) -> None:
        """Bind the lowest free head slot to a tenant of ``task`` (see ``MultiLoraTaskHeadSlots.bind``)."""
        self.task_head_slots.bind(
            adapter_name, self._task_head_host(), task, num_labels=num_labels, task_head_loader=task_head_loader)

    def _release_task_head_slot(self, adapter_name: str) -> None:
        """Unbind a tenant's head slot and restore its build-time weights in place."""
        self.task_head_slots.release(adapter_name, self._task_head_host(), self.multi_adapter._write_param_tensor)

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward_only(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        """Forward pass without gradient computation.

        Args:
            inputs: Model inputs.
            **kwargs: Additional arguments including disable_lora.

        Returns:
            Model outputs.
        """
        adapter_name = kwargs.get('adapter_name')
        disable_lora = kwargs.get('disable_lora', False)
        self._check_adapter_valid(adapter_name)
        with self.multi_adapter.adapter(adapter_name, disable_lora=disable_lora):
            return super().forward_only(inputs=inputs, **kwargs)

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward_backward(self, *, inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]],
                         **kwargs):
        adapter_name = kwargs.get('adapter_name')
        self._check_adapter_valid(adapter_name)
        with self.multi_adapter.adapter(adapter_name):
            if kwargs.get('forward_only'):
                return super().forward_backward(inputs=inputs, **kwargs)
            with self._stashed_gradients(adapter_name):
                outputs = super().forward_backward(inputs=inputs, **kwargs)
        self.optimizer_group[adapter_name].pending_failed = False
        return outputs

    def _before_backward_schedule(self, optimizer_config: MegatronOptimizerGroup) -> None:
        # The tenant's gradients are safe to reuse only after the writeback succeeds.
        optimizer_config.pending_failed = True

    @remote_function(dispatch='all')
    def step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self.multi_adapter.adapter(kwargs.get('adapter_name')), self._stashed_gradients(
                kwargs.get('adapter_name')):
            return super().step(**kwargs)

    @remote_function(dispatch='all')
    def zero_grad(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self.multi_adapter.adapter(kwargs.get('adapter_name')), self._stashed_gradients(
                kwargs.get('adapter_name')):
            return super().zero_grad(**kwargs)

    @remote_function()
    def lr_step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self.multi_adapter.adapter(kwargs.get('adapter_name')):
            return super().lr_step(**kwargs)

    @remote_function(dispatch='all')
    def set_loss(self, loss_cls: Union[Loss, Type[Loss], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        return super().set_loss(loss_cls, **kwargs)

    @contextmanager
    def optimizer_context(self, tenant_adapter_name: str):
        """Temporarily replace named_parameters so only the tenant's parameters are visible:
        its LoRA slot parameters plus its bound task head slot (a head-task tenant trains both).

        Takes the TENANT name: the LoRA pattern needs the physical slot name, but the head pattern
        keys on the tenant (``MultiLoraTaskHeadSlots.bindings``); passing the physical name would
        drop the head from every optimizer build.
        """
        physical = self.multi_adapter.find_lora_by_tenant(tenant_adapter_name).adapter_name
        pattern = re.compile(rf'\.lora_\w+\.{re.escape(physical)}\.')
        head_pattern = (
            self.task_head_slots.optimizer_pattern(tenant_adapter_name) if self.task_head_slots is not None else None)
        originals = []
        for module in self.model:
            orig = module.named_parameters

            def make_filtered(orig_fn):

                def filtered(prefix: str = '', recurse: bool = True, **kwargs):
                    for name, param in orig_fn(prefix=prefix, recurse=recurse, **kwargs):
                        if param.requires_grad and (pattern.search(name) or
                                                    (head_pattern is not None and head_pattern.search(name))):
                            yield name, param

                return filtered

            module.named_parameters = make_filtered(orig)
            originals.append((module, orig))
        try:
            yield
        finally:
            for module, orig in originals:
                module.named_parameters = orig

    @contextmanager
    def _tenant_gradient_io(self, optimizer_config: MegatronOptimizerGroup, operation: str):
        with self._distributed_training_scope(f'{operation} tenant gradients'):
            try:
                yield
            except Exception:
                optimizer_config.pending_failed = True
                raise

    @contextmanager
    def _stashed_gradients(self, tenant_adapter_name: str):
        """Keep a tenant's accumulated gradients out of the shared grad buffer between requests.

        Every tenant's parameters live in the one mcore grad buffer, whose zeroing and
        all-reduce cover the whole buffer. A request of another tenant interleaving between
        this tenant's backward and step would then wipe or re-reduce its gradients. So a
        gradient request restores the tenant's stash into the buffer, writes it back on success,
        and always zeros the tenant's slots. The parameters are the tenant's optimizer view
        (``optimizer_context``): its LoRA slot and head slot. A parameter created after the wrap
        keeps its gradients on ``.grad`` and is already private.
        """
        stash = self._tenant_grads.get(tenant_adapter_name)
        if stash is None:
            with self.optimizer_context(tenant_adapter_name):
                stash = self._tenant_grads[tenant_adapter_name] = {
                    param: None
                    for module in self.model
                    for _, param in module.named_parameters() if hasattr(param, 'main_grad')
                }
        optimizer_config = self.optimizer_group[tenant_adapter_name]
        try:
            with self._tenant_gradient_io(optimizer_config, 'restore'):
                for param, saved in stash.items():
                    if saved is not None:
                        param.main_grad.copy_(saved)
            yield
            with self._tenant_gradient_io(optimizer_config, 'stash'):
                for param, saved in stash.items():
                    main_grad = param.main_grad
                    if saved is None:
                        stash[param] = main_grad.detach().clone()
                    else:
                        saved.copy_(main_grad)
        finally:
            with self._tenant_gradient_io(optimizer_config, 'clear'):
                for param in stash:
                    param.main_grad.zero_()

    @remote_function(dispatch='all')
    def set_optimizer(self, optimizer_cls: Union[Optimizer, Type[Optimizer], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self.multi_adapter.adapter(kwargs.get('adapter_name')):
            with self.optimizer_context(kwargs.get('adapter_name')):
                # Multi lora cannot config use_distributed_optimizer/loss_scale/mix_precision
                kwargs.pop('use_distributed_optimizer', None)
                kwargs.pop('loss_scale', None)
                kwargs['fp16'] = False
                kwargs['bf16'] = True
                super().set_optimizer(optimizer_cls, **kwargs)

    @remote_function(dispatch='all')
    def set_lr_scheduler(self, scheduler_cls: Union[LRScheduler, Type[LRScheduler], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_lr_scheduler(scheduler_cls, **kwargs)

    @staticmethod
    def _rank_local_optimizer_path(checkpoint_dir: str) -> str:
        rank = dist.get_rank() if dist.is_initialized() else 0
        return os.path.join(checkpoint_dir, f'optimizer_rank_{rank}.safetensors')

    @staticmethod
    def _save_local_training_rng_state():
        from megatron.core import tensor_parallel

        rng_state = {
            'random_rng_state': random.getstate(),
            'np_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
        }
        # Backend-agnostic device RNG capture (CUDA / NPU / MPS). Key is kept as
        # 'cuda_rng_state' for backward compatibility with existing checkpoints.
        device_rng = Platform.get_device_rng_state()
        if device_rng is not None:
            rng_state['cuda_rng_state'] = device_rng
        rng_state['rng_tracker_states'] = tensor_parallel.get_cuda_rng_tracker().get_states()
        return rng_state

    @staticmethod
    def _load_local_training_rng_state(rng_state):
        from megatron.core import tensor_parallel

        random.setstate(rng_state['random_rng_state'])
        np.random.set_state(rng_state['np_rng_state'])
        torch.set_rng_state(rng_state['torch_rng_state'])
        # Backend-agnostic device RNG restore: tolerates ckpt produced on different
        # backend (key absent or None) and avoids hard-coded torch.cuda on NPU.
        if 'cuda_rng_state' in rng_state:
            Platform.set_device_rng_state(rng_state['cuda_rng_state'])
        tensor_parallel.get_cuda_rng_tracker().set_states(rng_state['rng_tracker_states'])

    def _save_multi_lora_optimizer(self, checkpoint_dir: str, optimizer_config, **kwargs):
        os.makedirs(checkpoint_dir, exist_ok=True)
        state_dict = {
            'checkpoint_version': 1,
            'iteration': optimizer_config.cur_step,
            'rng_state': self._save_local_training_rng_state(),
        }
        if optimizer_config.optimizer is not None:
            state_dict['optimizer'] = optimizer_config.optimizer.state_dict()
        if optimizer_config.lr_scheduler is not None:
            state_dict['opt_param_scheduler'] = optimizer_config.lr_scheduler.state_dict()

        save_state_dict(state_dict, self._rank_local_optimizer_path(checkpoint_dir))

        if dist.is_initialized():
            dist.barrier()

    def _load_multi_lora_optimizer(self, checkpoint_dir: str, adapter_name: str = '', **kwargs):
        no_load_optim = kwargs.pop('no_load_optim', False)
        no_load_rng = kwargs.pop('no_load_rng', True)
        optimizer_config = self.optimizer_group.get(adapter_name)
        state_dict = load_state_dict(self._rank_local_optimizer_path(checkpoint_dir))

        if not no_load_optim and optimizer_config is not None:
            if optimizer_config.optimizer is not None and 'optimizer' in state_dict:
                optimizer_config.optimizer.load_state_dict(state_dict['optimizer'])
                device = Platform.get_local_device()
                for _, group_state in optimizer_config.optimizer.state.items():
                    if not isinstance(group_state, dict):
                        continue
                    for k, v in group_state.items():
                        if isinstance(v, torch.Tensor):
                            group_state[k] = v.to(device)
            if optimizer_config.lr_scheduler is not None and 'opt_param_scheduler' in state_dict:
                restore_opt_param_scheduler(optimizer_config.lr_scheduler, state_dict['opt_param_scheduler'])
        # RNG is intentionally not restored (shared across tenants); the skip must never be silent:
        # warn on every dropped rng_state, even when the caller asked for restoration.
        if 'rng_state' in state_dict:
            if not no_load_rng:
                logger.warning('Skipping RNG state restoration in multi-tenant mode. '
                               'Global RNG is shared across tenants; restoring it would '
                               'affect other active adapters.')
            else:
                logger.warning('Checkpoint carries RNG state but multi-tenant mode does not restore it '
                               '(no_load_rng defaults to True on this path, and remote resume cannot '
                               'pass no_load_rng=false). The shared global RNG keeps its current stream; '
                               'stochastic ops (e.g. lora_dropout) will not replay the source run.')
        if optimizer_config is not None and 'iteration' in state_dict:
            optimizer_config.cur_step = state_dict['iteration']

    def _save_task_head_checkpoint(self, checkpoint_dir: str, adapter_name: Optional[str]) -> None:
        """Slot-pool form of the shared head checkpoint (see TrainableModel)."""
        super()._save_task_head_checkpoint(checkpoint_dir, adapter_name)

    def _task_head_state(self, adapter_name: Optional[str]) -> Dict[str, Any]:
        """The bound tenant's head weights out of its slot, under slot-independent
        'task_head.' keys; the LoRA base writes through the bridge and never sees the head."""
        return self.task_head_slots.export_state(adapter_name, self._task_head_host(),
                                                 self.multi_adapter._read_param_tensor)

    def _restore_task_head_state(self, adapter_name: Optional[str], state: Dict[str, Any]) -> None:
        """Restore a ``_task_head_state`` snapshot into the tenant's currently bound
        slot, in place. An empty snapshot passes (a rank without slots, a head-less
        checkpoint); a non-empty snapshot for a tenant that bound no head is a mismatched
        checkpoint that would silently lose the trained head -- fail loudly instead."""
        if not state:
            return
        self.task_head_slots.import_state(adapter_name, self._task_head_host(), state,
                                          self.multi_adapter._write_param_tensor)

    # lazy_collect=False: a checkpoint write the caller acts on immediately must block until it lands;
    # the lazy default would return the path while the actors are still inside _save_hf_format.
    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, timeout=3600)
    def save(self, name, output_dir: Optional[str] = None, interval=1, **kwargs):
        adapter_name = kwargs.pop('adapter_name', None)
        self._check_adapter_valid(adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        if optimizer_config.cur_step % interval != 0:
            return
        save_optimizer = kwargs.pop('save_optimizer', False)
        if save_optimizer:
            optimizer_config.require_finalized('save training state')

        if name is None:
            name = f'checkpoint-step-{optimizer_config.cur_step}'
        if output_dir is None:
            output_dir = 'output'
        # The lease carries the config writes and seals the save on every rank.
        lease = self._open_checkpoint(output_dir, name)
        checkpoint_dir = lease.path

        with lease, self.multi_adapter.save_context(adapter_name) as real_adapter_name:
            save_format = kwargs.pop('save_format', 'hf')  # 'hf' or 'megatron'
            # Capture the slot head while the tenant owns it: in hf format the head rides the adapter's
            # modules_to_save keys (SeqClsHead under the native name, decision/custom under scoring_head;
            # unified local == remote). Head-less tasks and the megatron dist-checkpoint format keep the sidecar.
            head_state = self._task_head_state(adapter_name)
            head_adapter_keys, head_module_names = self._task_head_adapter_keys(adapter_name, head_state)
            # Use partial to bind adapter_name to save_lora_converter
            lora_converter = partial(self.multi_adapter.save_lora_converter, adapter_name=real_adapter_name)
            # Mask non-target LoraParallelLinear modules so the bridge skips them,
            # avoiding Megatron-vs-HF key format mismatch in save_lora_converter.
            with self.multi_adapter.hf_lora_key_context(real_adapter_name):
                if save_format == 'hf':
                    lease.run(
                        self._save_hf_format,
                        checkpoint_dir,
                        real_adapter_name,
                        lease,
                        lora_converter=lora_converter,
                        head_adapter_keys=head_adapter_keys,
                        head_module_names=head_module_names)
                else:
                    lease.run(
                        self._save_megatron_format, checkpoint_dir, real_adapter_name, lora_converter=lora_converter)
            if save_format != 'hf' or not head_adapter_keys:
                lease.run(self._save_task_head_checkpoint, checkpoint_dir, adapter_name)

            lease.run(self._save_tokenizer, checkpoint_dir, adapter_name=adapter_name)
            if save_optimizer:
                with self.optimizer_context(adapter_name):
                    lease.run(
                        self._save_multi_lora_optimizer,
                        checkpoint_dir,
                        optimizer_config=optimizer_config,
                        **kwargs,
                    )
                trainer_state = {
                    'checkpoint_version': 1,
                    'cur_step': optimizer_config.cur_step,
                    'consumed_train_samples': kwargs.get('consumed_train_samples', 0),
                    'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
                    'component_states': kwargs.get('component_states', {}),
                }
                rank = dist.get_rank() if dist.is_initialized() else 0
                if rank == 0:
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    lease.run(
                        dump_trainer_state, trainer_state, os.path.join(checkpoint_dir, 'trainer_state.json'), indent=2)
            # Commit this rank's files, then the seal orders barrier + markers before rotation; the final
            # barrier guards rotation. Without it a remote save stays in staging and never completes.
            lease.commit()
            if dist.is_initialized():
                dist.barrier()

        return lease.target

    @remote_function(dispatch='all')
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        load_optimizer = kwargs.pop('load_optimizer', False)
        adapter_name = kwargs.pop('adapter_name', None)
        if output_dir is None:
            if os.path.exists(name):
                checkpoint_dir = name
            else:
                token = kwargs.pop('token', None)
                checkpoint_dir = HubOperation.download_model(name, token=token)
        else:
            checkpoint_dir = os.path.join(output_dir, name)
        bridge = self.strategy.bridge

        # Unified head keys ride the task-head slot, not the LoRA base: drop them at the converter
        # boundary (the bridge would not match them against any tenant module) and restore them
        # into the bound slot after the bridge load. Unrecognized modules_to_save keys fail loudly.
        def _converter(name, parameter, **converter_kwargs):
            if split_head_adapter_key(name, ALL_HEAD_MODULE_NAMES) is not None:
                return None
            return self.multi_adapter.load_lora_converter(name, parameter, **converter_kwargs)

        with (
                self.multi_adapter.save_context(adapter_name) as real_adapter_name,
                self.multi_adapter.hf_lora_key_context(real_adapter_name),
                _seq_cls_head_lora_load_gate(bridge),
        ):
            model = self.strategy.unwrap_model(self.model)
            bridge.load_weights(
                model, checkpoint_dir, peft_format=True, adapter_name=real_adapter_name, converter=_converter)
        self._load_task_head(checkpoint_dir, adapter_name)

        optimizer_config = self.optimizer_group.get(adapter_name)
        if optimizer_config is not None and optimizer_config.optimizer is not None:
            self._refresh_optimizer_weights(optimizer_config.optimizer)
        if load_optimizer:
            with self.optimizer_context(adapter_name):
                self._load_multi_lora_optimizer(checkpoint_dir, adapter_name=adapter_name, **kwargs)

        self._tenant_grads.pop(adapter_name, None)
        if optimizer_config is not None:
            optimizer_config.reset_backward_transaction()
        if dist.is_initialized():
            dist.barrier()

    # lazy_collect=False: the driver consumes the returned dict immediately (loop.resume
    # subscripts state['cur_step']); a lazy callable default would break it.
    # Restore time scales with checkpoint size and storage bandwidth, so the hang guard is configurable
    # (TWINKLE_RESUME_TIMEOUT_S); a large checkpoint over NFS legitimately outlasts a fixed hour.
    @remote_function(dispatch='all', collect='first', sync=True, lazy_collect=False, timeout=resume_timeout_s())
    def resume_from_checkpoint(self, checkpoint_dir, *, resume_only_model=False, **kwargs):
        adapter_name = kwargs.pop('adapter_name', None)
        self._check_adapter_valid(adapter_name)
        optimizer_config = self.optimizer_group.get(adapter_name)

        self.load(checkpoint_dir, load_optimizer=not resume_only_model, adapter_name=adapter_name, **kwargs)
        if resume_only_model:
            return {
                'cur_step': 0,
                'consumed_train_samples': 0,
                'gradient_accumulation_steps': optimizer_config.gradient_accumulation_steps,
                'component_states': {},
            }

        trainer_state_path = os.path.join(checkpoint_dir, 'trainer_state.json')
        if not os.path.isfile(trainer_state_path):
            raise FileNotFoundError(f'trainer_state.json not found in {checkpoint_dir}. '
                                    f'Ensure the checkpoint was saved with save_optimizer=True.')
        trainer_state = load_trainer_state(trainer_state_path)
        from twinkle.model.base import warn_cumulative_metric_state_not_restored
        warn_cumulative_metric_state_not_restored(optimizer_config, 'multi-lora megatron')

        if optimizer_config is not None:
            optimizer_config.cur_step = trainer_state['cur_step']
            optimizer_config.gradient_accumulation_steps = trainer_state['gradient_accumulation_steps']

        result = {
            'cur_step': trainer_state['cur_step'],
            'consumed_train_samples': trainer_state['consumed_train_samples'],
            'gradient_accumulation_steps': trainer_state['gradient_accumulation_steps'],
        }
        if 'component_states' in trainer_state:
            result['component_states'] = trainer_state['component_states']
        return result

    @remote_function(execute='first')
    def get_state_dict(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        # MultiLora.get_state_dict takes the tenant name positionally; kwargs here
        # only ever carries adapter_name.
        return self.multi_adapter.get_state_dict(kwargs.get('adapter_name'))

    @remote_function(dispatch='all', sync=True, timeout=3600)
    def add_adapter_to_model(
        self,
        adapter_name: str,
        config_or_dir: Union[Dict[str, Any], LoraConfig, str],
        **kwargs,
    ):
        # prevent opening requires_grad of the base model
        # prevent loading malicious code
        if isinstance(config_or_dir, str):
            raise ValueError('config_or_dir does not support str, '
                             'because loading config from modelhub may causing unexpected behavior')
        if not isinstance(config_or_dir, LoraConfig):
            raise ValueError('config_or_dir must be a LoraConfig instance')
        config_or_dir = deepcopy(config_or_dir)
        if config_or_dir.modules_to_save:
            # A classification/scoring head named in modules_to_save rides the tenant's task-head slot;
            # the shared check strips it (or refuses anything else).
            accept_head_modules_to_save(config_or_dir, kwargs.get('task') or self._default_head_task)
        self.multi_adapter.validate_tenant_target_modules(config_or_dir.target_modules,
                                                          getattr(config_or_dir, 'target_parameters', None))
        # Limit the max peft version in pyproject.toml, in case any newer version opens some untested module grad.
        config_or_dir.bias = 'none'
        config_or_dir.init_lora_weights = False
        config_or_dir.trainable_token_indices = None
        # ``task`` names the head this tenant trains (default: the deployment's; head-less binds no slot).
        # Checked BEFORE any state mutation so a mismatched add leaves no half-initialized tenant.
        task = kwargs.pop('task', None) or self._default_head_task
        task_head_loader = kwargs.pop('task_head_loader', None)
        # A tenant that names a task inherits the deployment's num_labels only when it IS the
        # deployment's task: a reranker / value tenant must not inherit a seq_cls default.
        num_labels = kwargs.pop('num_labels', self._default_num_labels if task == self._default_head_task else None)
        if task is not None and get_task_spec_obj(task).row().readout:
            # Bind BEFORE acquire so a host that cannot serve this tenant fails before any
            # state mutation; roll the binding back if the LoRA acquire fails.
            self._bind_task_head_slot(adapter_name, task, num_labels, task_head_loader)
        else:
            kwargs.pop('num_labels', None)
        self.optimizer_group[adapter_name] = self._construct_default_optimizer_group()
        self.optimizer_group[adapter_name].adapter_name = adapter_name
        self.optimizer_group[adapter_name].adapter_config = config_or_dir
        # Not expanded on this host: the tenant's request is its config as it stands.
        config_or_dir._requested_target_modules = config_or_dir.target_modules
        self.optimizer_group[adapter_name].gradient_accumulation_steps = kwargs.get('gradient_accumulation_steps', 1)
        # New tenant adapters may be created in training mode; invalidate the frozen-actor shortcut.
        self._eval_mode = False
        self._default_tokenizer = self.optimizer_group[adapter_name].template.processor
        try:
            self.multi_adapter.acquire_lora(tenant_adapter_name=adapter_name, config=config_or_dir)
        except Exception:
            self._release_task_head_slot(adapter_name)
            self.optimizer_group.pop(adapter_name, None)
            raise

    @remote_function()
    def set_template(self, template_cls: Union[Type[template.Template], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_template(template_cls, **kwargs)

    @remote_function()
    def set_processor(self, processor_cls: Union[Type[InputProcessor], str, Callable], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_processor(processor_cls, **kwargs)

    @remote_function()
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().add_metric(metric_cls, is_training, **kwargs)

    @remote_function()
    def remove_adapter(self, adapter_name: str):
        if adapter_name in self.optimizer_group:
            self.optimizer_group.pop(adapter_name)
        self._tenant_grads.pop(adapter_name, None)
        self.multi_adapter.release_lora(adapter_name)
        self._release_task_head_slot(adapter_name)

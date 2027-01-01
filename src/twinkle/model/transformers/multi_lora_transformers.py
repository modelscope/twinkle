# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import torch.distributed as dist
import transformers
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from peft import LoraConfig, PeftConfig, PeftModel, load_peft_weights
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from typing import Any, Callable, Dict, List, Literal, Optional, Type, Union

from twinkle import DeviceMesh, remote_class, remote_function, template, torch_util
from twinkle.data_format import InputFeature, Trajectory
from twinkle.hub import HubOperation
from twinkle.loss import Loss
from twinkle.metric import Metric
from twinkle.processor import InputProcessor
from twinkle.utils import get_logger
from ..base import ModelLoaderProtocol, accept_head_modules_to_save, split_head_adapter_key
from ..multi_lora import MultiLora, MultiLoraTaskHeadSlots
from ..tasks import ALL_HEAD_MODULE_NAMES, get_task_spec_obj
from .strategy import DeepSpeedStrategy
from .transformers import CHECKPOINT_ADAPTER_NAME, OptimizerGroup, TransformersModel, _default_adapter_name

logger = get_logger()


@remote_class()
class MultiLoraTransformersModel(TransformersModel, PreTrainedModel):
    # Class-level defaults so a subclass overriding __init__ wholesale (no super()) still reads
    # as a slot-less host instead of hitting AttributeError on the head-slot machinery.

    def __init__(
            self,  # noqa
            model_cls=None,
            model_id: Optional[str] = None,
            config: Optional[PretrainedConfig] = None,
            device_mesh: Optional[DeviceMesh] = None,
            mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
            strategy: Literal['accelerate', 'native_fsdp', 'deepspeed'] = 'accelerate',
            ddp_config: Dict[str, Any] = None,
            fsdp_config: Dict[str, Any] = None,
            deepspeed_config: Dict[str, Any] = None,
            lora_config: Dict[str, Any] = None,
            grad_scaler_config: Dict[str, Any] = None,
            memory_efficient_init: bool = False,
            max_loras: int = 5,
            max_r: int = 32,
            max_length: int = 8192,
            target_modules: Union[List[str], str] = 'all-linear',
            task: Optional[str] = None,
            task_head_loader: Optional[tuple] = None,
            num_labels: Optional[int] = None,
            max_num_labels: int = 100,
            model_loader: Optional[ModelLoaderProtocol] = None,
            gradient_checkpointing: bool = True,
            gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
            acc_strategy: str = 'token',
            model_arch: Optional[Dict[str, Any]] = None,
            kernels: Optional[List[str]] = None,
            fused_log_probs: bool = False,
            language_model_only: bool = False,
            **kwargs):
        new_special_tokens = kwargs.pop('new_special_tokens', None)
        if new_special_tokens:
            # Tenants share one frozen base tokenizer/embedding, so the vocab cannot be grown here;
            # pre-grow the tokenizer or use the single-tenant TransformersModel.
            raise ValueError('new_special_tokens is not supported on the multi-LoRA model.')
        os.environ['TOKENIZERS_PARALLELISM'] = 'true'
        self._try_init_process_group()
        super(PreTrainedModel, self).__init__()
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._fsdp_config = dict(fsdp_config or {})
        if self._fsdp_config.get('reshard_after_forward', True) is not True:
            raise ValueError('Multi-LoRA FSDP requires reshard_after_forward=True for safe adapter switching.')
        self._ddp_config = dict(ddp_config or {})
        if self._ddp_config.get('find_unused_parameters') is False or self._ddp_config.get('static_graph', False):
            raise ValueError('Multi-LoRA DDP requires find_unused_parameters=True and static_graph=False.')
        self._ddp_config.setdefault('find_unused_parameters', True)
        self._memory_efficient_init = memory_efficient_init
        self._router_replay_enabled = bool(kwargs.pop('enable_router_replay', False))
        self._router_replay_applied = False
        # Inherited TransformersModel forwards read this; without it every multi-LoRA forward dies on
        # AttributeError, and the caller's fused_log_probs would otherwise leak into from_pretrained.
        self._fused_log_probs = bool(fused_log_probs)
        # This fork overrides __init__ wholesale, so it must set _acc_strategy and model_arch itself
        # (both read by inherited TransformersModel code); model_arch gets the base normalization.
        self._acc_strategy = acc_strategy
        self.model_arch = dict(model_arch or {})
        for _role in ('language_model', 'vision_tower', 'aligner'):
            _value = self.model_arch.get(_role)
            self.model_arch[_role] = [_value] if isinstance(_value, str) else list(_value or [])
        self.language_model_only = bool(language_model_only)
        # Named above so it cannot leak into from_pretrained; the loader decides whether zero3
        # partitioning must wait for prepare_model_for_training (same seam as TransformersModel).
        self._decide_strategy(strategy, deepspeed_config=deepspeed_config, model_loader=model_loader)
        self.grad_scaler_config = grad_scaler_config
        self.lora_config = lora_config
        if model_id is not None:
            model_id = HubOperation.download_model(model_id)
        self.model_id = model_id
        self._model_loader = model_loader
        self._default_tokenizer = None
        if config is not None:
            self.hf_config = config
        elif model_loader is not None and model_id is not None:
            # Caller-supplied loader (see ModelLoaderProtocol) owns construction -- the same seam
            # TransformersModel uses.
            self.hf_config = model_loader.process_config(model_loader.build_config(model_id))
        else:
            from transformers import AutoConfig
            self.hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        if model_loader is None or model_id is None:
            if model_cls is None and getattr(self.hf_config, 'architectures', None):
                model_cls = self.hf_config.architectures[0]
            if model_cls is None:
                model_cls = AutoModelForCausalLM
            if isinstance(model_cls, str):
                model_cls = getattr(transformers, model_cls)
        if model_loader is not None and model_id is not None:
            processor = model_loader.process_tokenizer(model_loader.build_processor(model_id, self.hf_config))
            self._default_tokenizer = processor
            load_kwargs = {**kwargs, **self.strategy.init_kwargs()}
            with self.strategy.pretrained_load_context():
                model = model_loader.build_model(model_id, config=self.hf_config, processor=processor, **load_kwargs)
            self.model = model_loader.process_model(model)
        elif model_id is None:
            self.model = model_cls.from_config(self.hf_config, **kwargs)
        elif self._should_init_empty_pretrained_model_on_this_rank():
            self.model = self._init_empty_model_from_config(model_cls, **kwargs)
        else:
            # Trigger transformers' FSDP-aware loading: meta-device init + rank-0-only weight load.
            with self.strategy.pretrained_load_context():
                self.model = model_cls.from_pretrained(model_id, config=self.hf_config, **kwargs)
        if self.language_model_only:
            from .frozen_tower import mark_language_model_only
            mark_language_model_only(self.model, self.model_arch)
            self._apply_parameter_freezes(freeze_towers={'vision_tower': True, 'aligner': True})
        # from_pretrained/from_config may deepcopy the config; keep self.hf_config aligned with the
        # model's actual config (the packed/padding-free guard reads ``_attn_implementation``).
        self.hf_config = self.model.config
        # pop: tokenizer_id is not a from_pretrained argument, so it must not leak into the model
        # construction kwargs above.
        self.tokenizer_id = kwargs.pop('tokenizer_id', self.model_id)
        self._model_wrapped = False
        # This __init__ deliberately skips TransformersModel.__init__, so every flag that class
        # sets there must be mirrored here or the lazy-wrap path reads a missing attribute.
        self._model_prepared = False
        self.sp_strategy = None
        # Initialize expert parallel attributes (required by set_optimizer in TransformersModel)
        self.optimizer_group: Dict[str, OptimizerGroup] = {}
        self.multi_adapter = MultiLora(max_loras=max_loras, max_r=max_r, max_length=max_length)
        if kernels:
            from twinkle.kernel import kernelize, select_kernel_ops
            kernelize(self.model, select_kernel_ops(kernels))
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
                'use_reentrant': False,
                **(gradient_checkpointing_kwargs or {})
            })
        exclude_modules = None
        if self.language_model_only:
            from .frozen_tower import lora_excludes_for_language_model_only
            targets = self.multi_adapter.resolve_target_modules(target_modules, self.lora_config)
            exclude_modules = lora_excludes_for_language_model_only(self.model, self.model_arch, targets)
        self.model = self.multi_adapter.patch(
            self.model, target_modules=target_modules, lora_config=self.lora_config, exclude_modules=exclude_modules)
        # PEFT creates LoRA parameters in FP32; align the preallocated slots before FSDP2
        # records their parameter and gradient dtypes.
        self._ensure_lora_dtype(self.model)
        # Pre-allocate one head slot per LoRA slot on the unwrapped model so every slot's parameters
        # enter the DDP/FSDP wrap; ``task`` / ``num_labels`` only DEFAULT a tenant that names none.
        self._default_head_task = task or ('decision' if task_head_loader is not None else None)
        self._default_num_labels = num_labels
        self.max_num_labels = max_num_labels
        self.task_head_slots = MultiLoraTaskHeadSlots(
            max_loras, max_num_labels=max_num_labels, decision_loader=task_head_loader)
        self._build_task_head_slots()
        self.multi_adapter.save_initial_weights()
        # Active group for compatibility with single adapter
        self.active_group = None
        self.handler = self.register_global_mm_forward_hook()
        self.multi_adapter.reset_adapter_status()

    def _check_adapter_valid(self, adapter_name: str):
        assert adapter_name and adapter_name in self.optimizer_group, (f'Use a valid adapter_name first, '
                                                                       f'current is: {adapter_name}')

    def register_global_mm_forward_hook(self):

        def forward_hook(model, args, kwargs):
            active_adapter = model.active_adapters[0]
            active_adapter = self.multi_adapter.find_lora(active_adapter).tenant_adapter_name
            optimizer_group = self.optimizer_group[active_adapter]
            template = optimizer_group.template
            assert template is not None
            return template.pre_forward_hook(model, args, kwargs)

        model = self.strategy.unwrap_model(self.model)
        return model.register_forward_pre_hook(forward_hook, with_kwargs=True)

    def register_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        pass

    def unregister_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        pass

    def _lazy_wrap_model(self):
        if self._model_wrapped:
            return
        # PEFT freezes inactive slots. DDP must nevertheless register all slots,
        # since a later tenant may activate any of them on this resident model.
        head_slots = self.task_head_slots
        head_ctx = (head_slots.trainable_slots(self._task_head_host()) if head_slots is not None else nullcontext())
        with self.multi_adapter.trainable_slots(), head_ctx:
            super()._lazy_wrap_model()
            # Reset must restore the synchronized (and possibly sharded) basis,
            # not the rank-local initialization captured before model wrapping.
            self.multi_adapter.save_initial_weights()
            if head_slots is not None:
                head_slots.refresh_initial_weights(self._task_head_host(), self.multi_adapter._read_param_tensor)

    def _build_task_head_slots(self) -> None:
        """Pre-allocate the head slots on the unwrapped model (see ``MultiLoraTaskHeadSlots``);
        only the transformers device/dtype placement is backend-specific and stays here."""
        standard = get_task_spec_obj(MultiLoraTaskHeadSlots.STANDARD_HEAD)
        loader = self.task_head_slots.decision_loader
        builders = {
            MultiLoraTaskHeadSlots.STANDARD_HEAD:
            lambda: standard.align_head(self._task_head_host(), standard.build_head(self.hf_config, self.max_num_labels)
                                        )
        }
        if loader is not None:
            decision = get_task_spec_obj(MultiLoraTaskHeadSlots.DECISION_HEAD)
            builders[MultiLoraTaskHeadSlots.DECISION_HEAD] = lambda: decision.align_head(
                self._task_head_host(), self._build_task_head('decision', loader, None))
        self.task_head_slots.build(self._task_head_host(), builders)

    def _bind_task_head_slot(self, adapter_name: str, task: str, num_labels: Optional[int],
                             task_head_loader: Optional[tuple]) -> None:
        """Bind the lowest free head slot to a tenant of ``task`` (see ``MultiLoraTaskHeadSlots.bind``)."""
        self.task_head_slots.bind(
            adapter_name, self._task_head_host(), task, num_labels=num_labels, task_head_loader=task_head_loader)

    def _release_task_head_slot(self, adapter_name: str) -> None:
        """Unbind a tenant's head slot and restore its build-time weights in place; a host
        without a slot pool releases nothing."""
        if self.task_head_slots is not None:
            self.task_head_slots.release(adapter_name, self._task_head_host(), self.multi_adapter._write_param_tensor)

    def _maybe_apply_expert_parallel(self):
        if self._memory_efficient_init:
            raise NotImplementedError('Expert parallel is not supported with memory_efficient_init')
        return super()._maybe_apply_expert_parallel()

    def _ensure_target_parameter_lora_installed(self, config: LoraConfig) -> None:
        target_parameters = getattr(config, 'target_parameters', None)
        if not target_parameters:
            return
        if self._model_wrapped:
            raise RuntimeError('target_parameters LoRA must be installed before FSDP/DDP wrapping')
        if getattr(self, '_enable_expert_parallel', False):
            self.strategy.capture_pre_ep_state_if_needed(self.model, enable_ep=True)
            # Do not shard the MoE layers here: sharding must wait until the rank0 weight broadcast
            # during wrap_model -- ranks without materialized weights cannot be sharded yet.
        self.multi_adapter.patch_target_parameters(self.model, target_parameters)

    @contextmanager
    def _adapter_context(self, adapter_name: str, disable_lora: bool = False):
        """Activate a tenant while keeping FSDP2's trainable parameter set stable; the mask is
        restored inside ``MultiLora`` right after the PEFT calls that rewrite requires_grad."""
        with self.multi_adapter.adapter(adapter_name, disable_lora=disable_lora) as slot_name:
            yield slot_name

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward(self, *, inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        optimizer_config = self.optimizer_group[kwargs.get('adapter_name')]
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        self.multi_adapter.check_length(inputs)
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().forward(inputs=inputs, **kwargs)

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward_only(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        adapter_name = kwargs.get('adapter_name')
        disable_lora = kwargs.get('disable_lora', False)
        self._check_adapter_valid(adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        self.multi_adapter.check_length(inputs)
        with self._adapter_context(adapter_name, disable_lora=disable_lora):
            return super().forward_only(inputs=inputs, **kwargs)

    @remote_function(dispatch='slice_dp', collect='mean')
    def calculate_loss(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().calculate_loss(**kwargs)

    @remote_function()
    def backward(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().backward(**kwargs)

    @remote_function()
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type=2, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().clip_grad_norm(max_grad_norm, norm_type=norm_type, **kwargs)

    @remote_function()
    def step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().step(**kwargs)

    @remote_function()
    def zero_grad(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().zero_grad(**kwargs)

    @remote_function()
    def lr_step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().lr_step(**kwargs)

    @remote_function(dispatch='all')
    def set_loss(self, loss_cls: Union[Type[Loss], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_loss(loss_cls, **kwargs)

    @remote_function(dispatch='all')
    def set_optimizer(self, optimizer_cls: Union[Type[Optimizer], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().set_optimizer(optimizer_cls, **kwargs)

    @remote_function()
    def add_adapter_to_model(self, adapter_name: str, config_or_dir: Union[PeftConfig, str], **kwargs):
        adapter_mode = kwargs.pop('adapter_mode', 'lora')
        if adapter_mode != 'lora':
            raise ValueError(f'MultiLoraTransformersModel only supports LoRA adapters, got {adapter_mode!r}.')
        config = self._copy_lora_config(config_or_dir)
        if config.modules_to_save:
            # A classification/scoring head named in modules_to_save rides the tenant's task-head slot;
            # the shared check strips it (or refuses anything else).
            accept_head_modules_to_save(config, kwargs.get('task') or self._default_head_task)
        # Same order as TransformersModel._patch_adapter: a multimodal ``all-linear`` narrows before
        # prepare_adapter_config (in _register_adapter) can replace the sentinel with a name list.
        unwrapped_model = self.strategy.unwrap_model(self.model)
        freeze = {
            'freeze_llm': kwargs.pop('freeze_llm', False),
            'freeze_vit': kwargs.pop('freeze_vit', True),
            'freeze_aligner': kwargs.pop('freeze_aligner', True),
        }
        from twinkle.model.transformers.target_modules import expand_dense_all_linear, narrow_multimodal_all_linear
        if self.model_arch.get('vision_tower') or self.model_arch.get('aligner'):
            narrow_multimodal_all_linear(unwrapped_model, config, self.model_arch, **freeze)
        else:
            expand_dense_all_linear(unwrapped_model, config, self.model_arch)
        self.multi_adapter.validate_tenant_target_modules(config.target_modules,
                                                          getattr(config, 'target_parameters', None))
        self._register_adapter(adapter_name, config, **kwargs)

    @staticmethod
    def _copy_lora_config(config_or_dir: Union[PeftConfig, str]) -> LoraConfig:
        """Validate and copy a client-provided LoRA config before normalizing it."""
        if isinstance(config_or_dir, str):
            raise ValueError('Loading an adapter config from a model path or hub is not supported.')
        if not isinstance(config_or_dir, LoraConfig):
            raise TypeError('config_or_dir must be a LoraConfig instance.')
        return deepcopy(config_or_dir)

    def _register_adapter(self, adapter_name: str, config: LoraConfig, **kwargs) -> None:
        """Register an already validated LoRA configuration in a free slot."""
        # ``task`` names the head this tenant trains (default: the deployment's); head-less tasks
        # bind no slot. Checked BEFORE any state mutation so a failed add leaves no half-tenant.
        task = kwargs.pop('task', None) or self._default_head_task
        task_head_loader = kwargs.pop('task_head_loader', None)
        # A tenant that names a task inherits the deployment's num_labels only when it IS the
        # deployment's task: a reranker / value tenant must not inherit a seq_cls default.
        num_labels = kwargs.pop('num_labels', self._default_num_labels if task == self._default_head_task else None)
        if task is not None and get_task_spec_obj(task).row().readout:
            self._bind_task_head_slot(adapter_name, task, num_labels, task_head_loader)
        else:
            kwargs.pop('num_labels', None)
        config = self.strategy.prepare_adapter_config(config, self.strategy.unwrap_model(self.model))
        # Limit the max peft version in pyproject.toml, in case any newer version opens some untested module grad.
        config.bias = 'none'
        config.init_lora_weights = False
        config.trainable_token_indices = None
        try:
            self.optimizer_group[adapter_name] = self._construct_default_optimizer_group()
            self.optimizer_group[adapter_name].adapter_name = adapter_name
            self.optimizer_group[adapter_name].adapter_config = config
            _gas_default = kwargs.get('gradient_accumulation_steps', 1)
            self.optimizer_group[adapter_name].gradient_accumulation_steps = _gas_default
            self._default_tokenizer = self.optimizer_group[adapter_name].template.processor
            self._ensure_target_parameter_lora_installed(config)
            self.multi_adapter.acquire_lora(tenant_adapter_name=adapter_name, config=config)
        except Exception:
            self.optimizer_group.pop(adapter_name, None)
            self._release_task_head_slot(adapter_name)
            raise

    @remote_function()
    def set_lr_scheduler(self, scheduler_cls: Union[Type[LRScheduler], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_lr_scheduler(scheduler_cls, **kwargs)

    @remote_function()
    def set_template(self, template_cls: Union[Type[template.Template], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_template(template_cls, **kwargs)

    @remote_function()
    def set_processor(self, processor_cls: Union[Type[InputProcessor], str, Callable], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_processor(processor_cls, **kwargs)

    @remote_function(collect='first')
    def get_state_dict(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_read_scope():
            return self.multi_adapter.get_state_dict(kwargs.get('adapter_name'))

    def _adapter_read_scope(self):
        # ZeRO-3 leaves a partitioned parameter's data as an empty 1D shard, while MultiLora slices the
        # rank axis on the full layout; gather the trainable adapter/head parameters before reading.
        unwrapped = self.strategy.unwrap_model(self.model)
        return self._params_read_scope([p for p in unwrapped.parameters() if p.requires_grad])

    def _get_adapter_state_dict_for_save(self, adapter_name: str) -> dict:
        with self._adapter_read_scope():
            adapter_state = self.multi_adapter.get_state_dict(adapter_name)
        # CPU weights may still share storage with the live slot while an async save is pending.
        return {
            key: torch_util.to_local_tensor(value).detach().to('cpu', copy=True)
            for key, value in adapter_state.items()
        }

    def _optimizer_param_name_mapping(self, adapter_name: str, optimizer: Optimizer) -> Dict[str, str]:
        """Map the tenant's physical names to checkpoint-stable ones: its LoRA slot to the PEFT
        ``default`` name, its head slot leaf to ``task_head.`` (a re-add after remove() may bind a
        different physical slot)."""
        tenant = self.multi_adapter.find_lora_by_tenant(adapter_name)
        physical_token = f'.{tenant.adapter_name}.'
        checkpoint_token = f'.{CHECKPOINT_ADAPTER_NAME}.'
        head_prefix = self.task_head_slots.leaf_prefix(adapter_name) if self.task_head_slots is not None else None
        mapping = {}
        for group in optimizer.param_groups:
            for name in group.get('param_names', []):
                checkpoint_name = name.replace(physical_token, checkpoint_token)
                if head_prefix is not None and name.startswith(head_prefix):
                    checkpoint_name = f'task_head.{name[len(head_prefix):]}'
                if checkpoint_name != name:
                    mapping[name] = checkpoint_name
        return mapping

    def _optimizer_state_transform(self, adapter_name: str, for_load: bool):
        return self.multi_adapter.optimizer_state_transform(adapter_name, for_load)

    def _optimizer_checkpoint_kwargs(self, adapter_name: str, optimizer: Optimizer, for_load: bool) -> Dict[str, Any]:
        if isinstance(self.strategy, DeepSpeedStrategy):
            # An engine checkpoint round-trips state under DeepSpeed's own names and live shapes, so it
            # refuses the tenant renaming and the max_r->r reshape; keep the slot layout and say so.
            logger.warning(
                'DeepSpeed engine checkpoints keep the live multi-LoRA slot layout: the tenant name mapping and '
                'the max_r->r optimizer reshape are not applied, so this optimizer state resumes only into the '
                'same slot layout.')
            return {}
        return super()._optimizer_checkpoint_kwargs(adapter_name, optimizer, for_load)

    def _task_head_state(self, adapter_name: Optional[str]) -> Dict[str, Any]:
        """The bound tenant's head weights out of its slot, under slot-independent
        'task_head.' keys; the LoRA base writes through the peft path and never sees
        the head."""
        return self.task_head_slots.export_state(
            adapter_name, self._task_head_host(), self.multi_adapter._read_param_tensor) if (
                self.task_head_slots is not None) else super()._task_head_state(adapter_name)

    def _restore_task_head_state(self, adapter_name: Optional[str], state: Dict[str, Any]) -> None:
        """Restore a ``_task_head_state`` snapshot into the tenant's bound slot, in place.
        An empty snapshot passes; a non-empty one for a tenant that bound no head fails loudly."""
        if not state:
            return
        if self.task_head_slots is None:
            super()._restore_task_head_state(adapter_name, state)
            return
        self.task_head_slots.import_state(adapter_name, self._task_head_host(), state,
                                          self.multi_adapter._write_param_tensor)

    # lazy_collect=False: see TransformersModel.save -- a checkpoint write the caller acts on immediately
    # must block until it lands, or the run's final save is torn down with the actor before writing.
    @remote_function(collect='first', lazy_collect=False)
    def save(self, name, output_dir: Optional[str] = None, interval=1, **kwargs):
        adapter_name = kwargs.get('adapter_name')
        self._check_adapter_valid(adapter_name)
        self._lazy_wrap_model()
        with self._adapter_context(adapter_name), self.multi_adapter.save_context(adapter_name):
            checkpoint_dir = super().save(name, output_dir, interval, **kwargs)
        if dist.is_initialized():
            dist.barrier()
        return checkpoint_dir

    def _load_rng_state(self, rng_path):
        # The global RNG is shared across tenants (same rule as the Megatron multi-LoRA host): a
        # resume must not re-seed the stream the other active adapters draw their dropout from.
        logger.warning('Skipping RNG state restoration in multi-tenant mode. The global RNG is shared '
                       'across tenants; restoring it would change other active adapters\' dropout stream. '
                       'Stochastic ops will not replay the source run.')

    @remote_function()
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        adapter_name = kwargs.get('adapter_name')
        self._check_adapter_valid(adapter_name)
        # Establish the synchronized reset basis before checkpoint weights can
        # replace it, including when load is the first model operation.
        self._lazy_wrap_model()
        with self._adapter_context(adapter_name), self.multi_adapter.save_context(adapter_name):
            load_optimizer = kwargs.get('load_optimizer', False)
            if output_dir is None:
                if os.path.exists(name):
                    checkpoint_dir = name
                else:
                    token = kwargs.pop('token', None)
                    checkpoint_dir = HubOperation.download_model(name, token=token)
            else:
                checkpoint_dir = os.path.join(output_dir, name)
            model = self.strategy.unwrap_model(self.model)
            restored = False
            if isinstance(model, PeftModel):
                # Load to CPU to avoid safetensors device issues in Ray environment
                adapter_weights = load_peft_weights(checkpoint_dir, device='cpu')
                # A native-head seq_cls/reranker/decision adapter stores its head under PEFT
                # modules_to_save keys; this host keeps the head in a task-head slot. The head keys
                # must leave the LoRA state before set_state_dict (it would drop them silently); the
                # shared restore then writes them into the bound slot. An unrecognized modules_to_save
                # key fails loudly instead of being silently dropped.
                lifted = {}
                for key in list(adapter_weights):
                    split = split_head_adapter_key(key, ALL_HEAD_MODULE_NAMES)
                    if split is not None:
                        lifted[split[1]] = adapter_weights.pop(key)
                self.multi_adapter.set_state_dict(adapter_name, adapter_weights)
                restored = self._restore_head_adapter_keys(lifted, adapter_name)
            if not restored:
                self._load_task_head_checkpoint(checkpoint_dir, adapter_name)

            if load_optimizer:
                self._restore_training_state(checkpoint_dir, adapter_name=adapter_name)
        if dist.is_initialized():
            dist.barrier()

    @remote_function()
    def set_grad_scaler(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_grad_scaler(**kwargs)

    @remote_function()
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().add_metric(metric_cls, is_training, **kwargs)

    @remote_function(collect='first', lazy_collect=False)
    def calculate_metric(self, is_training, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        return super().calculate_metric(is_training, **kwargs)

    @remote_function()
    def remove_adapter(self, adapter_name: str):
        if adapter_name in self.optimizer_group:
            self.optimizer_group.pop(adapter_name)
        self.multi_adapter.release_lora(adapter_name)
        self._release_task_head_slot(adapter_name)

    def _get_nb_trainable_parameters(self, adapter_name, model):
        with self._adapter_context(adapter_name):
            return self.multi_adapter.get_nb_trainable_parameters(adapter_name)

    def _get_trainable_parameters_example(self, adapter_name, model):
        with self._adapter_context(adapter_name):
            return self.multi_adapter.get_trainable_parameters_example(adapter_name)

    def _get_trainable_parameters(self, adapter_name):
        with self.multi_adapter.adapter(adapter_name) as real_adapter_name:
            params = super()._get_trainable_parameters(real_adapter_name)
        # The base pattern only matches ``.lora_<x>.<adapter>.`` names; add the bound head slot's
        # trainable params explicitly or its gradients would never update.
        if self.task_head_slots is None:
            return params
        head = self.task_head_slots.head_of(adapter_name, self._task_head_host())
        if head is not None:
            prefix = self.task_head_slots.leaf_prefix(adapter_name)
            for name, param in head.named_parameters():
                if param.requires_grad:
                    # ``leaf_prefix`` already ends with a dot.
                    params[f'{prefix}{name}'] = param
        return params
